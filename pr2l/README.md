# pr2l — the reproduction itself

The PR2L pipeline. Data flows from top to bottom. Every other folder imports from here.

| Step | File | What it does |
|---|---|---|
| 1 | `subsample.py` | Downloads the Habitat-Web human demonstrations and takes the paper's subsample (7,824 trajectories). |
| 2 | `render.py` | Replays the selected demonstrations in the simulator and stores frames, actions and poses. |
| 3 | `vlm_features.py` | Feeds a frame and a question to the VLM (Prismatic 7B) and reads the hidden states of its last two layers. Model loading also lives here. |
| 4 | `encode.py` | Encodes every frame with step 3 and stores the result on disk. |
| 4 | `pca.py` | Fits the PCA basis that reduces 4096 dimensions to 1024 and measures the variance lost. |
| 5 | `convert_npy.py` | Rewrites the stored representations as arrays that load quickly during training. |
| 6 | `dataset.py` | Assembles one trajectory's representations, actions and GPS/compass readings into policy inputs. |
| 6 | `policy.py` | The policy network: frame-summary Transformer + side inputs + 2-layer LSTM. |
| 6 | `train.py` | Trains the policy by behaviour cloning (BC). |
| 7 | `evaluate.py` | Runs the policy in 20 unseen buildings and measures success and SPL. Also holds the language-ablation and state-saving options. |
