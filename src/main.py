

from layer import Layer
from model  import Sequential

model = Sequential([
    Layer(3),
    Layer(2),
    Layer(1)
],optimizer='batch',learning_rate=0.1)

train_x = [
    [0,0,0],
    [0,0,1],
    [0,1,0]
    [1,1,1]
    ]

train_y = [
    [0],
    [1],
    [1]
    [1],
    ]

model.fit(train_x,train_y,epoch=10000)

for i in ([1,1,1],[1,1,0],[0,1,1],[0,0,0],[1,0,0],[0, 0, 1],[0, 1, 0],[1, 0, 1]):
    p = model.predic(i)
    print(p)