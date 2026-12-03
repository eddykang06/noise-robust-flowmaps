"""Pool-3 activations of ADM's evaluator (openai/guided-diffusion evaluations/evaluator.py, imported
unmodified from the working directory) for each npz batch -> one npz keyed ref, sample, real.
Usage: python adm_dump.py <out.npz> <ref.npz> <sample.npz> <real.npz>   (adm-tf env)."""
import sys

import numpy as np
import tensorflow.compat.v1 as tf

sys.path.insert(0, ".")
import evaluator  # noqa: E402

config = tf.ConfigProto(allow_soft_placement=True)
config.gpu_options.allow_growth = True
ev = evaluator.Evaluator(tf.Session(config=config))
ev.warmup()
out, *batches = sys.argv[1:]
np.savez(out, **{name: ev.read_activations(path)[0] for name, path in zip(("ref", "sample", "real"), batches)})
