print (range(6))

if 1 < 3:
    print ("test")

import os

print([2]*4)

print('\d')

list1 = [1, 2, 3, 4, 5]
list1.remove(3)
print(list1)
print(sum(list1))
print(list1.sort(reverse=True))
print(list1)

list2 = [1, 2, 3, 4, 5]
print(f'adding 2 lists\n{list1 + list2}')

print(list(range(10)))

f = lambda x,y,z: x*y/z*z
print(f'f(1, 5, 78) = {f(1, 5, 78)}')