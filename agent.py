from BAPEnvironment import BAPEnvironment
from BAPInstance import Vessel
from typing import List, Tuple, Dict
from torch.distributions import Categorical
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool, GATv2Conv, HeteroConv, Linear, HGTConv
from torch_geometric.data import Data, Batch, HeteroData


class GNNEncoder(nn.Module):
    """
    Graph Neural Network encoder for heterogeneous bipartite graphs (vessels ↔ berths).
    Uses HeteroConv with GATv2Conv for attention-based message passing.
    No initial embedding - works directly with input features.
    Both vessel and berth nodes get updated through attention mechanism.
    """
    def __init__(self, vessel_features_dim: int, berth_features_dim: int,
                 edge_features_dim: int, hidden_dim: int = 64, num_layers: int = 3, 
                 num_heads: int = 4):
        super(GNNEncoder, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.vessel_features_dim = vessel_features_dim
        self.berth_features_dim = berth_features_dim
        self.num_heads = num_heads
        
        # Heterogeneous GNN layers with attention
        self.convs = nn.ModuleList()
        
        # First layer: takes original dimensions
        self.convs.append(HeteroConv({
            ('vessel', 'to', 'berth'): GATv2Conv(
                (vessel_features_dim, berth_features_dim), 
                hidden_dim, 
                edge_dim=edge_features_dim,
                heads=num_heads,
                concat=False,
                add_self_loops=False  # No self-loops in bipartite graphs
            ),
            ('berth', 'to', 'vessel'): GATv2Conv(
                (berth_features_dim, vessel_features_dim), 
                hidden_dim,
                edge_dim=edge_features_dim, 
                heads=num_heads,
                concat=False,
                add_self_loops=False  # No self-loops in bipartite graphs
            ),
        }, aggr='sum'))
        
        # Remaining layers: work in hidden_dim
        for _ in range(num_layers - 1):
            self.convs.append(HeteroConv({
                ('vessel', 'to', 'berth'): GATv2Conv(
                    hidden_dim, 
                    hidden_dim,
                    edge_dim=edge_features_dim,
                    heads=num_heads,
                    concat=False,
                    add_self_loops=False  # No self-loops in bipartite graphs
                ),
                ('berth', 'to', 'vessel'): GATv2Conv(
                    hidden_dim, 
                    hidden_dim,
                    edge_dim=edge_features_dim,
                    heads=num_heads,
                    concat=False,
                    add_self_loops=False  # No self-loops in bipartite graphs
                ),
            }, aggr='sum'))
        
        # Layer normalization for each node type
        self.vessel_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.berth_norms  = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        
    def forward(self, vessel_features: torch.Tensor, berth_features: torch.Tensor,
                edge_index: torch.Tensor, edge_attr: torch.Tensor, 
                batch: torch.Tensor = None):
        """
        Args:
            vessel_features: Vessel node features [num_vessels, vessel_features_dim]
            berth_features: Berth node features [num_berths, berth_features_dim]
            edge_index: Edge indices [2, num_edges]
            edge_attr: Edge features [num_edges, edge_features_dim]
            batch: Batch assignment [num_nodes] (for batched graphs)
        
        Returns:
            node_embeddings: [num_vessels + num_berths, hidden_dim]
            graph_embedding: [batch_size, hidden_dim] or [1, hidden_dim]
        """
        num_vessels = vessel_features.size(0)
        num_edges = edge_index.size(1) // 2  # Undirected edges
        
        # No initial embedding - use original features directly
        x_dict = {'vessel': vessel_features, 'berth': berth_features}
        
        # Split edge_index into vessel->berth and berth->vessel
        edge_index_v2b = edge_index[:, :num_edges]
        edge_index_b2v = edge_index[:, num_edges:]
        edge_attr_v2b = edge_attr[:num_edges]
        edge_attr_b2v = edge_attr[num_edges:]
        
        edge_index_dict = {
            ('vessel', 'to', 'berth'): edge_index_v2b,
            ('berth', 'to', 'vessel'): edge_index_b2v,
        }
        
        edge_attr_dict = {
            ('vessel', 'to', 'berth'): edge_attr_v2b,
            ('berth', 'to', 'vessel'): edge_attr_b2v,
        }
        
        # Message passing with attention
        for i in range(self.num_layers):
            x_dict_new = self.convs[i](x_dict, edge_index_dict, edge_attr_dict)
            
            # Layer norm and activation
            x_dict_new['vessel'] = self.vessel_norms[i](x_dict_new['vessel'])
            x_dict_new['vessel'] = F.elu(x_dict_new['vessel'])
            
            x_dict_new['berth'] = self.berth_norms[i](x_dict_new['berth'])
            x_dict_new['berth'] = F.elu(x_dict_new['berth'])
            
            # Residual connections (only after first layer since dims change)
            if i > 0:
                x_dict['vessel'] = x_dict['vessel'] + x_dict_new['vessel']
                x_dict['berth']  = x_dict['berth'] + x_dict_new['berth']
            else:
                x_dict = x_dict_new
        
        # Concatenate for output (vessels first, then berths)
        x = torch.cat([x_dict['vessel'], x_dict['berth']], dim=0)
        
        # Global graph embedding
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        graph_embedding = global_mean_pool(x, batch)
        
        return x, graph_embedding


class SingleGNNAgent(nn.Module):
    """
    Agent that uses a single GNN over a unified bipartite graph containing
    ALL vessels (arrived + future) and ALL berths.

    Each edge carries a one-hot status vector (columns 2-4 of edge_features):
        [1, 0, 0]  valid        – vessel arrived, berth not forbidden after skip.
        [0, 1, 0]  illegal_skip – vessel arrived but edge was forbidden by a skip.
        [0, 0, 1]  future       – vessel has not yet arrived.

    Architecture:
    1. GNN processes the unified graph (vessels ↔ berths) with all 6 edge features.
    2. An edge scorer produces a raw logit for every (vessel, berth) edge.
       Full edge vector: [wtsp_score_norm, wait_cost_norm, valid, illegal_skip, future, handling_norm].
    3. The skip logit comes from a dedicated MLP fed with the global graph embedding
       (mean-pool over all node embeddings), so it sees the full state context.
    4. The action distribution is over [valid_edge_0, ..., valid_edge_k, skip].
       illegal_skip and future edges are never directly selectable.
    """
    # Column indices in the edge feature vector
    # Edge features: [wtsp_score_norm, wait_cost_norm, valid, illegal_skip, future, handling_norm]
    IDX_VALID        = 2
    IDX_ILLEGAL_SKIP = 3
    IDX_FUTURE       = 4

    def __init__(self, vessel_features_dim: int = 4, berth_features_dim: int = 3,
                 edge_features_dim: int = 6, hidden_dim: int = 64, num_layers: int = 3):
        super(SingleGNNAgent, self).__init__()

        self.hidden_dim          = hidden_dim
        self.vessel_features_dim = vessel_features_dim
        self.berth_features_dim  = berth_features_dim
        self.edge_features_dim   = edge_features_dim

        # Single GNN over the unified graph
        self.gnn = GNNEncoder(
            vessel_features_dim=vessel_features_dim,
            berth_features_dim=berth_features_dim,
            edge_features_dim=edge_features_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers
        )

        # --- Two-branch edge scorer ---
        #
        # Branch A — "local ranking" branch: operates on the 3 numeric edge features
        # [wtsp_score_norm, wait_cost_norm, handling_norm] (cols 0, 1, 5).
        # Kept shallow so the gradient path is short to the most informative signals.
        self.edge_scorer_local = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )

        # Branch B — "context" branch: takes the full GNN embedding to capture
        # interactions (e.g. berth congestion, future arrivals).
        self.edge_scorer_context = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )

        # Skip scorer: global graph embedding → scalar logit
        self.skip_scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, graph_data: Data,
                num_vessels: int) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Forward pass.

        Args:
            graph_data:  PyTorch Geometric Data for the unified graph.
            num_vessels: Total number of vessels (arrived + future) in this graph.

        Returns:
            edge_logits: [num_edges]  raw logit for every (vessel, berth) edge.
            skip_logit:  [1]          skip logit from global graph embedding.
            info:        Dict with intermediate tensors for debugging.
        """
        vessel_features = graph_data.x_vessels
        berth_features  = graph_data.x_berths

        # GNN message passing
        node_emb, graph_emb = self.gnn(
            vessel_features,
            berth_features,
            graph_data.edge_index,
            graph_data.edge_attr
        )

        # Score every v→b edge (first half of the doubled undirected edge list)
        num_edges  = graph_data.edge_index.size(1) // 2
        edge_index = graph_data.edge_index
        edge_attr  = graph_data.edge_attr

        # Vectorised edge scoring — two branches summed
        v_idx = edge_index[0, :num_edges]              # [E]
        b_idx = edge_index[1, :num_edges]              # [E]
        vessel_embs = node_emb[v_idx]                  # [E, hidden_dim]
        berth_embs  = node_emb[num_vessels + b_idx]    # [E, hidden_dim]
        edge_feats  = edge_attr[:num_edges]             # [E, edge_features_dim]

        # Branch A: local ranking from numeric edge features: cols 0, 1, 5
        # = [wtsp_score_norm, wait_cost_norm, handling_norm]
        local_feats  = torch.stack([edge_feats[:, 0], edge_feats[:, 1], edge_feats[:, 5]], dim=1)
        local_logits = self.edge_scorer_local(local_feats).squeeze(-1)             # [E]

        # Branch B: context from GNN node embeddings
        context_inputs  = torch.cat([vessel_embs, berth_embs], dim=1)             # [E, 2*H]
        context_logits  = self.edge_scorer_context(context_inputs).squeeze(-1)    # [E]

        edge_logits = local_logits + context_logits                               # [E]

        # Skip logit from global graph embedding (sum-pooled over all nodes)
        skip_logit = self.skip_scorer(graph_emb.squeeze(0)).squeeze(-1).unsqueeze(0)  # [1]

        # One-hot status columns (kept in info for masking / debugging)
        status = edge_attr[:num_edges, self.IDX_VALID:self.IDX_FUTURE + 1]  # [E, 3]

        info = {
            'node_emb':  node_emb,
            'graph_emb': graph_emb,
            'status':    status,
        }

        return edge_logits, skip_logit, info

    def build_action_mask(self, graph_data: Data, edge_logits: torch.Tensor,
                          env, device=None) -> torch.Tensor:
        """
        Build a boolean action mask for [valid_edge_0, ..., valid_edge_k, skip].

        Only VALID edges ([1,0,0]) are exposed as assignment actions.
        However, a valid edge is further masked if its target berth is occupied
        (the one-hot encodes skip-forbidden status, not berth availability).

        The skip action is masked out when dominated or meaningless.

        Args:
            graph_data:  Unified graph Data object.
            edge_logits: [num_edges] tensor (used for device/sizing).
            env:         BAPEnvironment instance.
            device:      Target device.

        Returns:
            Boolean tensor of shape [num_valid_edges + 1].
        """
        if device is None:
            device = edge_logits.device

        num_edges = edge_logits.shape[0]
        status    = graph_data.edge_attr[:num_edges, self.IDX_VALID:self.IDX_FUTURE + 1]
        valid_mask = (status[:, 0] > 0.5)  # [num_edges], True for valid edges
        valid_indices = valid_mask.nonzero(as_tuple=True)[0]

        num_valid = len(valid_indices)
        mask = torch.ones(num_valid + 1, dtype=torch.bool, device=device)

        # Further mask valid edges whose target berth is currently occupied
        berth_occupied = torch.tensor(
            [env.vessel_to_berth[b] is not None for b in range(env.instance.num_berths)],
            dtype=torch.bool, device=device,
        )
        valid_berths = graph_data.edge_index[1, valid_indices].to(device)
        mask[:num_valid] = ~berth_occupied[valid_berths]

        # Clear forbidden-skip set when no future vessels remain and all berths free
        all_berths_free = all(env.vessel_to_berth[b] is None
                               for b in range(env.instance.num_berths))
        if not env.to_arrive_vessels and all_berths_free:
            env.forbidden_edges_after_skip.clear()

        # Mask skip when dominated or no meaningful event to skip to
        if (not env.to_arrive_vessels and all_berths_free) or env.skip_is_dominated():
            mask[-1] = False

        return mask

    def select_action(self, graph: Dict, env, deterministic: bool = False) -> Tuple:
        """
        Select the best action: either (vessel_idx, berth_id) from VALID edges, or 'skip'.

        Args:
            graph:         Unified graph dictionary from BAPEnvironment.get_state().
            env:           BAPEnvironment instance.
            deterministic: If True, argmax; if False, sample.

        Returns:
            (vessel_idx, berth_id): Assignment action.
            (-1, 0):               Skip action.
        """
        graph_data  = self._dict_to_data(graph)
        num_vessels = len(graph['node_features_vessels'])

        with torch.no_grad():
            edge_logits, skip_logit, _ = self.forward(graph_data, num_vessels)

        num_edges     = edge_logits.shape[0]
        status        = graph_data.edge_attr[:num_edges, self.IDX_VALID:self.IDX_FUTURE + 1]
        valid_mask    = (status[:, 0] > 0.5)
        valid_indices = valid_mask.nonzero(as_tuple=True)[0]
        valid_logits  = edge_logits[valid_indices]  # [num_valid]
        combined_scores = torch.cat([valid_logits, skip_logit])
        mask = self.build_action_mask(graph_data, edge_logits, env)
        combined_scores = combined_scores.masked_fill(~mask, float('-inf'))
        probs = torch.softmax(combined_scores, dim=0)
        # print(probs)
        if deterministic:
            action_idx = torch.argmax(probs)
        else:
            dist = Categorical(probs)
            action_idx = dist.sample()

        if action_idx.item() == len(valid_logits):
            return (-1, 0)
        else:
            orig_edge_idx = valid_indices[action_idx].item()
            vessel_idx = graph_data.edge_index[0, orig_edge_idx].item()
            berth_id   = graph_data.edge_index[1, orig_edge_idx].item()
            return (vessel_idx, berth_id)

    def _dict_to_data(self, graph_dict: Dict) -> Data:
        """
        Convert the unified graph dictionary (from BAPEnvironment.get_state()) to a
        PyTorch Geometric Data object.

        Creates undirected edges (vessel ↔ berth) for bidirectional message passing.
        Edge features for the reverse (berth→vessel) direction are duplicated.
        """
        vessels_np = np.array(graph_dict['node_features_vessels'], dtype=np.float32)
        berths_np  = np.array(graph_dict['node_features_berths'],  dtype=np.float32)

        # Handle empty vessel case
        if vessels_np.size == 0:
            vessels_np = np.zeros((0, self.vessel_features_dim), dtype=np.float32)
        if len(vessels_np.shape) == 1:
            vessels_np = vessels_np.reshape(1, -1)
        if len(berths_np.shape) == 1:
            berths_np = berths_np.reshape(1, -1)

        x_vessels   = torch.tensor(vessels_np, dtype=torch.float)
        x_berths    = torch.tensor(berths_np,  dtype=torch.float)
        num_vessels = x_vessels.size(0)

        if num_vessels == 0 or len(graph_dict['edge_index']) == 0:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr  = torch.zeros((0, self.edge_features_dim), dtype=torch.float)
        else:
            ei_np          = np.array(graph_dict['edge_index'],   dtype=np.int64)
            ea_np          = np.array(graph_dict['edge_features'], dtype=np.float32)
            edge_index_v2b = torch.tensor(ei_np, dtype=torch.long).t().contiguous()  # [2, E]
            edge_index_b2v = torch.stack([edge_index_v2b[1], edge_index_v2b[0]], dim=0)
            edge_index     = torch.cat([edge_index_v2b, edge_index_b2v], dim=1)

            edge_attr_v2b  = torch.tensor(ea_np, dtype=torch.float)
            edge_attr      = torch.cat([edge_attr_v2b, edge_attr_v2b], dim=0)

        data           = Data(edge_index=edge_index, edge_attr=edge_attr)
        data.x_vessels = x_vessels
        data.x_berths  = x_berths
        data.num_vessels = num_vessels
        return data

    def _move_data_to_device(self, data: Data, device: torch.device) -> Data:
        data.edge_index = data.edge_index.to(device)
        data.edge_attr  = data.edge_attr.to(device)
        data.x_vessels  = data.x_vessels.to(device)
        data.x_berths   = data.x_berths.to(device)
        return data

    def save_weights(self, filepath: str, print_msg: bool = False):
        torch.save({
            'model_state_dict':      self.state_dict(),
            'vessel_features_dim':   self.vessel_features_dim,
            'berth_features_dim':    self.berth_features_dim,
            'edge_features_dim':     self.edge_features_dim,
            'hidden_dim':            self.hidden_dim,
        }, filepath)
        if print_msg:
            print(f"Model weights saved to: {filepath}")

    def load_weights(self, filepath: str, device: str = 'cpu'):
        checkpoint = torch.load(filepath, map_location=device)
        if isinstance(checkpoint, dict) and 'agent_state_dict' in checkpoint:
            self.load_state_dict(checkpoint['agent_state_dict'])
            print(f"Model weights loaded from PPO checkpoint: {filepath}")
            return
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.load_state_dict(checkpoint['model_state_dict'])
            print(f"Model weights loaded from legacy checkpoint: {filepath}")
        else:
            self.load_state_dict(checkpoint)
            print(f"Model weights loaded from: {filepath}")


class Agent:
    """
    Agent wrapper that uses SingleGNNAgent for action selection.
    """
    def __init__(self, environment: BAPEnvironment, hidden_dim: int = 64,
                 num_layers: int = 3, use_gnn: bool = True):
        self.environment = environment
        self.use_gnn = use_gnn
        self.action_log = []

        if use_gnn:
            self.model = SingleGNNAgent(
                vessel_features_dim=4,   # [time_relative, priority, min_handling_time, max_handling_time]
                berth_features_dim=3,    # [remaining_time, min_priority_weight, max_priority_weight]
                edge_features_dim=6,     # [wtsp_score_norm, wait_cost_norm, valid, illegal_skip, future, handling_norm]
                hidden_dim=hidden_dim,
                num_layers=num_layers
            )
            self.model.eval()

    def select_action(self, state: Dict, deterministic: bool = False) -> Tuple:
        """
        Select action based on current state.

        Args:
            state:         Unified graph dictionary from BAPEnvironment.get_state().
            deterministic: If True, select argmax; if False, sample.

        Returns:
            (vessel_idx, berth_id): Assignment action, or (-1, 0) for skip, or None.
        """
        if self.use_gnn:
            if len(state['node_features_vessels']) == 0:
                return None
            return self.model.select_action(state, self.environment, deterministic)
        else:
            return self._heuristic_action(state)

    def solve(self, verbose=0, deterministic=True):
        """Solve the problem using the agent's policy."""
        terminated  = False
        step_counter = 0
        self.action_log = []
        # step() returns the next state, so the graph is only built once per decision
        state = self.environment.get_state()

        while not terminated:
            current_time = self.environment.state.current_time
            action = self.select_action(state, deterministic)
            if action is None:
                break

            vessel_idx, berth_id = action

            action_record = {
                'step':                  step_counter,
                'current_time':          current_time,
                'vessel_idx':            vessel_idx,
                'berth_id':              berth_id,
                'num_arrived_vessels':   len(self.environment.arrived_vessels),
                'num_to_arrive_vessels': len(self.environment.to_arrive_vessels),
            }

            if vessel_idx == -1:
                action_record['action_type'] = 'skip'
            else:
                vessel = self.environment.arrived_vessels[vessel_idx]
                action_record['action_type']          = 'assign'
                action_record['vessel_id']            = vessel.id
                action_record['vessel_arrival_time']  = vessel.arrival_time
                action_record['vessel_priority']      = vessel.priority
                action_record['handling_time']        = vessel.handling_times[berth_id]

            state, reward, terminated, _ = self.environment.step(action)

            action_record['reward']           = reward
            action_record['new_current_time'] = self.environment.state.current_time

            if vessel_idx != -1 and 'vessel' in locals() and hasattr(vessel, 'start_time'):
                action_record['vessel_start_time']   = vessel.start_time
                action_record['vessel_end_time']     = vessel.end_time
                action_record['vessel_waiting_time'] = vessel.waiting_time

            self.action_log.append(action_record)
            step_counter += 1

        return self.environment

    def save_action_log(self, filepath):
        """Save the action log to a JSON file."""
        import json
        with open(filepath, 'w') as f:
            json.dump(self.action_log, f, indent=2)
        return filepath

    def _heuristic_action(self, state: Dict) -> Tuple:
        """Simple heuristic: assign first arrived vessel to first free berth."""
        num_arrived = state.get('num_arrived', len(state['node_features_vessels']))

        if num_arrived == 0:
            return None

        for berth_id, berth_features in enumerate(state['node_features_berths']):
            if berth_features[0] == 0:  # remaining_time == 0
                return (0, berth_id)

        return (-1, 0)  # Skip if no berth is free



if __name__ == "__main__":
    # Example usage
    print("Initializing environment...")
    env = BAPEnvironment(instance_directory="instances-small/")

    print("Creating GNN agent...")
    agent = Agent(environment=env, hidden_dim=64, num_layers=3, use_gnn=True)

    print("Resetting environment...")
    state = env.reset()
    done = False

    step = 0
    total_reward = 0

    print("\nStarting episode...")
    print("=" * 80)

    while not done:
        action = agent.select_action(state)
        if action is None:
            print("No action possible, ending episode.")
            break

        if action[0] == -1:
            state, reward, done, info = env.step(action)
            step += 1
            print(f"Step {step}: SKIP | Cost: {reward:.2f} | Total: {total_reward:.2f}")
        else:
            vessel_id, berth_id = action
            state, reward, done, info = env.step(action)
            step += 1
            print(f"Step {step}: Vessel {vessel_id} -> Berth {berth_id} | "
                  f"Cost: {reward:.2f} | Total: {total_reward:.2f}")

        total_reward += reward

    print("=" * 80)
    print(f"\nEpisode finished!")
    print(f"Total steps: {step}")
    print(f"Total cost (objective): {total_reward:.2f}")
