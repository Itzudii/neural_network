import math
x = 0.39645379383139145

print(1 / (1 + math.exp(-x)))
print((0.6607563230523191*3)/5)

#formula z = iw+b
#  1 input n1
#  15 biassum n1 w=5, b=10
# 0.999999694097773 activation n1
# \/
# 0.6666664627318487 bias sum n2 w=2, b=3
# 0.6607563230523191 activation n2
# \/
# 0.39645379383139145 bias sum n3 w=3, b=5
# 0.5978353485862931 activation n3 output

# MSE n3 : (0.5978353485862931-1)^2
print(math.pow(1-0.5978353485862931,2))
# 0.16173640684670842

# dL/da3 = 2(a3-1)(a3)
print(2*())

