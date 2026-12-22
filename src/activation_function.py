import math

def sigmoid(x):
    return (1/(1+math.exp(-x)))

def sigmoid_derivative(x):
    sig = sigmoid(x)
    return sig * (1 - sig)


def tanh(x):
    return (math.exp(x) - math.exp(-x))/(math.exp(x) + math.exp(-x))

def tanh_derivative(x):
    return 1 - tanh(x) ** 2


def relu(x):
    return max(0,x)

def relu_derivative(x):
    return 1 if x > 0 else 0


def leaky_relu(x, alpha=0.01):
    return x if x > 0 else alpha * x

def leaky_relu_derivative(x, alpha=0.01):
    return 1 if x > 0 else alpha


def linear(x):
    return x

def linear_derivative(x):
    return 1


def softplus(x):
    return math.log1p(math.exp(x))

def softplus_derivative(x):
    return sigmoid(x)


def elu(x, alpha=1.0):
    return x if x > 0 else alpha * math.expm1(x)

def elu_derivative(x, alpha=1.0):
    return 1 if x > 0 else alpha * math.exp(x)


def swish(x):
    return x * sigmoid(x)

def swish_derivative(x):
    s = sigmoid(x)
    return s + x * s * (1 - s)


def gelu(x):
    phi = 0.5 * (1 + math.erf(x / math.sqrt(2)))
    return x * phi

def gelu_derivative(x):
    phi = 0.5 * (1 + math.erf(x / math.sqrt(2)))
    pdf = math.exp(-(x ** 2) / 2) / math.sqrt(2 * math.pi)
    return phi + x * pdf


def softmax(values):
    max_value = max(values)
    exps = [math.exp(x - max_value) for x in values]
    total = sum(exps)
    return [x / total for x in exps]
