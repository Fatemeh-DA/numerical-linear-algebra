import numpy as np

# Example:
# 1*x1 + 2*x2 + 5*x3 + 4*x4 + 4*x5 + 3*x6 + 10*x7 + 10*x8 = 4
# 10*x1 + 7*x2 + 10*x3 + 5*x4 + 8*x5 + 4*x6 + 2*x7 + 4*x8 = 7
# 3*x1 + 3*x2 + 3*x3 + 7*x4 + 4*x5 + 9*x6 + 6*x7 + 8*x8 = 8
# 6*x1 + 4*x2 + 4*x3 + 3*x4 + 3*x5 + 10*x6 + 7*x7 + 10*x8 = 9
# 2*x1 + 6*x2 + 7*x3 + 4*x4 + 10*x5 + 4*x6 + 7*x7 + 7*x8 = 3
# 5*x1 + 3*x2 + 5*x3 + 7*x4 + 8*x5 + 1*x6 + 10*x7 + 1*x8 = 1
# 8*x1 + 3*x2 + 6*x3 + 4*x4 + 6*x5 + 5*x6 + 1*x7 + 4*x8 = 1
# 2*x1 + 2*x2 + 6*x3 + 6*x4 + 8*x5 + 6*x6 + 3*x7 + 1*x8 = 7

# initialize the matrix
A = np.array([[ 1,  2,  5,  4,  4,  3, 10, 10],
       [10,  7, 10,  5,  8,  4,  2,  4],
       [ 3,  3,  3,  7,  4,  9,  6,  8],
       [ 6,  4,  4,  3,  3, 10,  7, 10],
       [ 2,  6,  7,  4, 10,  4,  7,  7],
       [ 5,  3,  5,  7,  8,  1, 10,  1],
       [ 8,  3,  6,  4,  6,  5,  1,  4],
       [ 2,  2,  6,  6,  8,  6,  3,  1]])

# initialize the RHS vector
b = np.array([4, 7, 8, 9, 3, 1, 1, 7])


# This function modifies the input matrix A and vector b in place, transforming A to an upper triangular form through Gaussian elimination
def gaussianElimination(A, b):
    n = b.size
    
    # pivot row
    h = 0 
    
    # pivot column
    k = 0 
    
    while h < n and k < n:
        
        # Find the k-th pivot
        indx_max = h + np.argmax(A[h:n,k])
        
        if A[indx_max, k] == 0:
            k = k + 1
        else:
            A[[h, indx_max]] = A[[indx_max, h]]
            for i in range(h + 1, n):
                m = A[i, k] / A[h, k]
                
                # Fill with zeros the lower part of pivot column
                A[i, k] = 0
                
                b[i] = b[i] - b[h] * m
                
                for j in range(k + 1, n):
                    A[i, j] = A[i, j] - (A[h, j] * m)
                
            h = h + 1
            k = k + 1

gaussianElimination(A, b)

print("Upper Triangular Matrix A: ")
print(A)
print("Modified Vector b: ")
print(b)

# Returns the solution vector x for the system of linear equations
def solve(A, b):
    n = b.size
    x = np.zeros(n)
    
    for i in range(n - 1, -1 , -1):

        sum = 0
        for j in range(i + 1, n):
            sum += A[i, j] * x[j]
        x[i] = (b[i] - sum) / A[i, i]
    return x

    
# Display the solution vector x
print("X: ")      
print(solve(A, b))


