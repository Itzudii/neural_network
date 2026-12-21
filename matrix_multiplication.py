a=[[1,2],
   [3,4],
   [6,7]]

b=[[5,6,6],
   [7,8,2]]

final = []

for i in range(len(a)):
   n = a[i]
   v=[]
   for k in range(len(b[0])): 
      result = 0
      for j in range(len(b)):
         result += n[j]*b[j][k]
      v.append(result)
      result = 0
   final.append(v)
print(final)