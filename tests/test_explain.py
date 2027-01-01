import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import unittest
from importlib.util import find_spec

import numpy as np

from latentlens import Pipeline
from latentlens.dashboard import encode
from latentlens.explain import LAYERS, confusion_facts, neuron_box, receptive_field


class ExplanationTests(unittest.TestCase):
    def test_fields(self):
        for (name, _, _), side, size in zip(LAYERS, [24, 12, 8, 4], [5, 6, 14, 16]):
            field = receptive_field(name)
            self.assertEqual(neuron_box(*field, 0, 0), (0, 0, size, size))
            self.assertEqual(
                neuron_box(*field, side - 1, side - 1), (28 - size, 28 - size, 28, 28)
            )

    def test_confusion(self):
        stats = confusion_facts(np.array([0, 0, 1, 1]), np.array([0, 1, 2, 2]))
        self.assertEqual(stats["errors"], 3)
        self.assertEqual(stats["most_common"], [1, 2])
        self.assertEqual(stats["rates"][0][0], 0.5)

    @unittest.skipUnless(
        find_spec("torch")
        and shutil.which("node")
        and Path("reference/models/006-cnn.npz").exists(),
        "Requires PyTorch, Node and the CNN checkpoint",
    )
    def test_browser_gradients(self):
        import torch
        import torch.nn.functional as F
        from latentlens.bench import TorchCNN

        model = Pipeline.load("reference/models/006-cnn.npz")
        w = {k: dict(data=encode(v), shape=v.shape) for k, v in model.arrays().items()}
        bundle = dict(models={"cnn": dict(weights=w)}, digits=list("13489"))
        web = Path("latentlens/web")
        js = (web / "engine.js").read_text() + (web / "gradients.js").read_text()
        x = np.random.default_rng(5).normal(0.2, 0.4, 784).astype(np.float32)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.js"
            path.write_text(
                "const bundle="
                + json.dumps(bundle)
                + ";\n"
                + js
                + "\nconst x=decode("
                + json.dumps(encode(x))
                + ");"
                + """
              const trace=[], result=infer("cnn",x,trace);
              const cams=digits.map((d,i)=>Array.from(gradcam(trace,result,i)));
              const maps=trace.map((t,i)=>{
                const p=t.values.indexOf(Math.max(...t.values));
                return [Array.from(t.values),p,Array.from(neuronGradient(trace,i,p%t.channels,Math.floor(p/t.channels)))];
              });
              console.log(JSON.stringify({cams,maps}));
              """
            )
            browser = json.loads(subprocess.check_output(["node", str(path)]))
        network = TorchCNN(model.classifier)
        X = torch.tensor(x.reshape(1, 1, 28, 28), requires_grad=True)
        maps = []
        a = X
        for i in range(2):
            a = F.relu(F.conv2d(a, network.weights[i], network.biases[i]))
            maps.extend([a, F.max_pool2d(a, 2)])
            a = maps[-1]
        hidden = F.relu(
            a.permute(0, 2, 3, 1).flatten(1) @ network.weights[2] + network.biases[2]
        )
        logits = hidden @ network.weights[3] + network.biases[3]
        for i, cam in enumerate(browser["cams"]):
            grad = torch.autograd.grad(logits[0, i], maps[2], retain_graph=True)[0]
            heat = F.relu((maps[2] * grad.mean((2, 3), keepdim=True)).sum(1))
            expected = heat / (heat.max() + 1e-8)
            np.testing.assert_allclose(
                cam, expected.detach().flatten().numpy(), atol=2e-5
            )
        for a in maps[::2]:
            a.register_hook(lambda grad: grad.clamp(min=0))
        for layer, (values, idx, g) in zip(maps, browser["maps"]):
            flat = layer.permute(0, 2, 3, 1).flatten()
            np.testing.assert_allclose(values, flat.detach().numpy(), atol=1e-5)
            expected = torch.autograd.grad(flat[idx], X, retain_graph=True)[0]
            np.testing.assert_allclose(g, expected.flatten().numpy(), atol=1e-5)
