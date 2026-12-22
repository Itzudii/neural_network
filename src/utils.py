

def square_error(predicted,actual):
    return (predicted-actual) ** 2

def square_error_derivative(predicted,actual):
    return 2 * (predicted-actual)

def binary_cross_entropy(predicted, actual):
    predicted = max(1e-7, min(predicted, 1-1e-7))
    return -(actual * math.log(predicted)+ (1-actual) * math.log(1-predicted))


def binary_cross_entropy_derivative(predicted, actual):
    predicted = max(1e-7, min(predicted, 1-1e-7))
    return (-actual / predicted+ (1-actual) / (1-predicted))

def mean(lst:list):
    return sum(lst)/len(lst)

def calculate_mean_of_loss(a):
    ps = [item.copy() for item in a[0]]
    count = len(a)

    for sample in a[1:]:
        for i in range(len(ps)):
            ps[i][0] += sample[i][0]
            ps[i][1] += sample[i][1]

    for i in range(len(ps)):
        ps[i][0] /= count
        ps[i][1] /= count

    return ps



def get_loss_func(type_):
    funcs = {
        "sse":(square_error,square_error_derivative),
        "mse":(square_error,square_error_derivative),
        "bce":(binary_cross_entropy,binary_cross_entropy_derivative)
    }
    return funcs[type_]


from src.activation_function import *

def get_activation_func(type_):
    funcs = {
        "sigmoid":(sigmoid,sigmoid_derivative),
        "tanh":(tanh,tanh_derivative),
        "relu":(relu,relu_derivative),
        "leaky_relu":(leaky_relu,leaky_relu_derivative),
        "linear":(linear,linear_derivative),
        "softplus":(softplus,softplus_derivative),
        "elu":(elu,elu_derivative),
        "swish":(swish,swish_derivative),
        "gelu":(gelu,gelu_derivative),
        # "softmax":(softmax,), expermintal not compatable
    }
    return funcs[type_]