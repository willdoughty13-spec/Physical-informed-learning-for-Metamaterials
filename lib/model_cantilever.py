import torch
import torch.nn as nn

# PI-GANO MODEL - 2D CANTILEVER BEAM (STATIC LINEAR ELASTICITY)
# Operator mapping learned in nondimensional form:
# (E/E_ref, nu, H/L, q/q_ref, x/L, y/L) -> u*(x*, y*) and v*(x*, y*)
# Model takes three encodings as input:
# 1. par: global case-level parameter token carrying [E/E_ref, nu, H/L, q/q_ref], encoded by the branch net
# 2. shape_coor: geometry describing point cloud encoded by the DG geometry encoder into one global shape vector
# 3. x_coor, y_coor: nondimensional query coordinate where the solution is evaluated
# Output is the nondimensional displacement field at the query coordinate.
# Stresses are not directly predicted; they are recovered by auto-differentiation during
# training/testing and compared against normalized ABAQUS ground truth.
# Architecture follows GANO (Geometry-Aware Neural Operator from the PI-GANO paper).



#Section 1: Geometry encoder
#Takes point cloud describing domain geoemtry and compresses 
# it to a single global shape embedding vector via mean pooling
#Geometry learns from point coordinates, not the shape
#For our cantilever, the shape_coor subset(Left edge clamp nodes by default)
#described the varying geometry(L, H, vary per case)


class DG(nn.Module):
    def __init__(self, config):
        super().__init__()
        #point cloud encoder: maps each x,y coordinate t a feauture vector, 
        #then mean pools across all geometry describing points to get one global shape vector

        trunk_layers = [nn.Linear(2, config['model']['fc_dim']), nn.Tanh()]
        for _ in range(config['model']['N_layer'] -1):
            trunk_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
        self.branch = nn.Sequential(*trunk_layers)

    def forward(self, shape_coor, shape_flag):

        enc = self.branch(shape_coor)
        enc_masked = enc * shape_flag.unsqueeze(-1)
        #mean pool over real nodes only(sum/ count of real nodes)
        denom = torch.sum(shape_flag.unsqueeze(-1), 1, keepdim=True).clamp_min(1e-12)
        Domain_enc = torch.sum(enc_masked, 1, keepdim=True) / denom
        return Domain_enc
    
#Section 2: main operator network
#Combines the geometry encoder (DG), a physics paramter encoder(branch, and two trunk networks(one per output field:u and v)

class GANO_cantilever(nn.Module):
    def __init__(self, config):
        super().__init__()
        #Geometry encoder
        self.DG =DG(config)

        # Physics parameter encoder (Branch Network)
        # Input: one global case token [E/E_ref, nu, H/L, q/q_ref]
        # The same pooling path is kept so the overall GANO structure stays intact.
        trunk_layers = [nn.Linear(4, 2 * config['model']['fc_dim']), nn.Tanh()]
        for _ in range(config['model']['N_layer'] -1):
            trunk_layers.append(nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim']))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim']))
        self.branch = nn.Sequential(*trunk_layers)
        self.kinematic_mode = config['model'].get('kinematic_mode', 'none')
        self.node_feature_mode = config['model'].get('node_feature_mode', 'none')

        coord_input_dim = 2
        if self.node_feature_mode == 'node_type':
            # x, y plus a 4-channel one-hot node-type indicator:
            # [pde, traction, free, clamp]
            coord_input_dim = 6
        elif self.node_feature_mode != 'none':
            raise ValueError(f'Unsupported node feature mode: {self.node_feature_mode}')

        #coordinate lifting layers
        #Lift local query coordinate into feature space before combining with
        #the global geometry embedding.
        self.xy_lift_u = nn.Linear(coord_input_dim, config['model']['fc_dim'])
        self.xy_lift_v = nn.Linear(coord_input_dim, config['model']['fc_dim'])

        #trunk network u
        #predicts horizontal displacement u(x,y)
        #Input: concantenated [xy_local_u(fc_dim), domain_enc(fc_dim)] = 2*fc_dim
        #Ouput: scalar u at each query coordinate
        self.FC1u=nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC2u=nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC3u=nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC4u=nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])

        #Trunk network v
        #Predicts vertical displacement v(x,y)
        self.FC1v=nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC2v=nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC3v=nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC4v=nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])

        self.act = nn.Tanh()

    def predict_geometry_embedding(self, shape_coor, shape_flag):
        '''
        returns geometry embedding only. 
        Used in post-training analysis to inspect what the geomtery encoder learned about shape variation(L,H)
        '''
        return self.DG(shape_coor, shape_flag)

    def _build_query_features(self, x_coor, y_coor, node_features=None):
        xy = torch.cat((x_coor.unsqueeze(-1), y_coor.unsqueeze(-1)), -1)

        if self.node_feature_mode == 'none':
            return xy

        if self.node_feature_mode == 'node_type':
            if node_features is None:
                raise ValueError(
                    'This cantilever model expects node-type features, but none were provided.'
                )
            if node_features.shape[:-1] != xy.shape[:-1]:
                raise ValueError(
                    f'Node feature shape {tuple(node_features.shape)} is incompatible with query shape {tuple(xy.shape)}.'
                )
            if node_features.shape[-1] != 4:
                raise ValueError(
                    f'Expected 4 node-type channels, received {node_features.shape[-1]}.'
                )
            return torch.cat((xy, node_features), -1)

        raise ValueError(f'Unsupported node feature mode: {self.node_feature_mode}')
    

    def forward(self, x_coor, y_coor, par, par_flag, shape_coor, shape_flag, node_features=None):
        B, mD = x_coor.shape
        #Step 1: encoder domain geometry into global shape vector
        Domain_enc = self.DG(shape_coor, shape_flag)
        #Step 2: lift query coordinate and fuse with geometry embedding
        query_features = self._build_query_features(x_coor, y_coor, node_features=node_features)
        xy_local_u = self.xy_lift_u(query_features)
        xy_local_v = self.xy_lift_v(query_features)

        #concatenate local coordinate feautures with broadcasted global geometry vector
        xy_global_u = torch.cat((xy_local_u, Domain_enc.repeat(1, mD, 1)), -1)
        xy_global_v = torch.cat((xy_local_v, Domain_enc.repeat(1, mD, 1)), -1)

        # Step 3: encode physics parameters via branch network and masked maxpool
        enc = self.branch(par)
        mask = par_flag.unsqueeze(-1).bool()
        enc_masked = enc.masked_fill(~mask, float('-inf'))
        enc = torch.amax(enc_masked, dim=1, keepdim=True)
        enc = torch.where(torch.isfinite(enc), enc, torch.zeros_like(enc))



        #Step 4: predict u -geometry-coordinate feautures modulated by physics kernel
        u = self.FC1u(xy_global_u)
        u = self.act(u)
        u = u * enc
        u = self.FC2u(u)
        u = self.act(u)
        u = u * enc
        u = self.FC3u(u)
        u = self.act(u)
        u = self.FC4u(u)
        u_raw = torch.mean(u*enc, -1)

        #Step 5, predict v- same structure
        v = self.FC1v(xy_global_v)
        v = self.act(v)
        v = v * enc
        v = self.FC2v(v)
        v = self.act(v)
        v = v * enc
        v = self.FC3v(v)
        v = self.act(v)
        v = self.FC4v(v)
        v_raw = torch.mean(v*enc, -1)

        if self.kinematic_mode in ('clamp_neutral_axis', 'clamp_axis_zero'):
            u = x_coor * y_coor * u_raw
            v = x_coor * v_raw
            return u, v

        if self.kinematic_mode in ('clamp_only', 'clamp_x_zero'):
            u = x_coor * u_raw
            v = x_coor * v_raw
            return u, v

        return u_raw, v_raw
    


