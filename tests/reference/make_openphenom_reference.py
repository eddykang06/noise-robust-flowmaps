"""Writes tests/reference/openphenom_predict.pt: the official OpenPhenom MAEModel.predict (recursionpharma/OpenPhenom
at the pinned revision, its own code) on fixed C = 1 inputs, on CPU. MAEModel needs transformers, whose versions that
load it need huggingface_hub < 1, so run with a side folder of those packages first on the path:
    pip install --target <deps> "transformers==4.46.1" "huggingface_hub==0.26.2" && pip install --target <deps> --no-deps "timm==1.0.11"
    python tests/reference/make_openphenom_reference.py <deps> tests/reference/openphenom_predict.pt"""
import hashlib, importlib.util, sys
import torch
deps, out = sys.argv[1:3]
sys.path.insert(0, deps)
from huggingface_hub import snapshot_download
REVISION = "0f92333685f6e9f031b804c70fe246f9b05ae90d"
local = snapshot_download("recursionpharma/OpenPhenom", revision=REVISION, allow_patterns=["*.py", "*.json", "model.safetensors"])
spec = importlib.util.spec_from_file_location("OpenPhenom", f"{local}/__init__.py", submodule_search_locations=[local])
sys.modules["OpenPhenom"] = importlib.util.module_from_spec(spec)
from OpenPhenom.huggingface_mae import MAEConfig, MAEModel
model = MAEModel(MAEConfig.from_pretrained(local))
with open(f"{local}/model.safetensors", "rb") as f:
    model.load_state_dict(torch.load(f, map_location="cpu")["state_dict"])
model = model.eval()
model.return_channelwise_embeddings = False
x = torch.cat([torch.randint(0, 256, (2, 1, 256, 256), generator=torch.Generator().manual_seed(0), dtype=torch.uint8),
               torch.linspace(0, 255, 256).round().to(torch.uint8).expand(1, 1, 256, 256).clone()])
with torch.no_grad():
    y = model.predict(x)
torch.save({"revision": REVISION, "inputs_sha256": hashlib.sha256(x.numpy().tobytes()).hexdigest(), "embeddings": y}, out)
print(y.shape, hashlib.sha256(x.numpy().tobytes()).hexdigest())
