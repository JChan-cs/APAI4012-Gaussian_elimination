import numpy as np
import math 

test = [3, 4, 10]

def gauss(A, b):
    """
    Performs Gaussian elimination to solve n*n system of Ax=b without pivoting

    Parameters:
    A: nxn matrix 
    b: nx1 matrix 

    Returns:
    x: nx1 solution matrix of values of x1 to xn

    If zero pivot is found, return error.
    """
    n = len(A)
    A = A.astype(float)  
    b = b.astype(float) 

    # Forward elimination
    for i in range(n):
        if A[i][i] == 0:
            return "Error"
        
        for h in range(i+1, n):
            factor = A[h, i]/A[i, i]
            A[h, i:] = A[h, i:] - factor*A[i, i:]
            b[h] = b[h] - factor*b[i]

        if A[n-1][n-1] == 0:
           return "Error"
        
    # Backwards Substitution
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        left = b[i]
        for j in range(i+1, n):
                left =left - A[i][j]*x[j]
        
        x[i] = round(left.item()/A[i][i].item(), 4)
    
    return x



print('For Ax = b,')

for i in test:

    # Generating random matrices for A and b 
    A = np.random.randint(-1000, 1000, size=(i, i))
    b = np.random.randint(-1000, 1000, size=(i, 1))

    # Printing Answers
    print('When A =')
    print(A)
    print('and b =')
    print(b)

    x = gauss(A, b)
    print('Solution x =')
    print(x)