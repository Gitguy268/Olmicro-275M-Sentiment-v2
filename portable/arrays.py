import numpy as np


class ArrayOps:
    def __init__(self, xp):
        self.xp = xp

    def constant(self, x):
        a = np.asarray(x)
        if a.dtype.kind == "f":
            a = a.astype("float32")
        return self.xp.array(a)

    def mean(self, x):
        return self.xp.mean(x, axis=-1, keepdims=True)

    def sum(self, x):
        return self.xp.sum(x, axis=-1, keepdims=True)

    def softplus(self, x):
        return self.xp.logaddexp(x, 0.0)

    def sigmoid(self, x):
        return self.xp.exp(-self.xp.logaddexp(0.0, -x))

    def softmax(self, x):
        e = self.xp.exp(x - self.xp.max(x, axis=-1, keepdims=True))
        return e / self.sum(e)

    def rsqrt(self, x):
        return 1.0 / self.xp.sqrt(x)

    def expand(self, x, axis):
        return self.xp.expand_dims(x, axis)

    def __getattr__(self, name):
        return getattr(self.xp, name)
