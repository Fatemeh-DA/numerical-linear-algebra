import numpy as np

# Example:
# 3*x1 + 8*x2 + 8*x3 + 8*x4 + 8*x5 + 5*x6 + 6*x7 = 4
# 7*x1 + 6*x2 + 2*x3 + 1*x4 + 1*x5 + 4*x6 + 1*x7 = 4
# 10*x1 + 10*x2 + 5*x3 + 2*x4 + 3*x5 + 2*x6 + 9*x7 = 5
# 10*x1 + 6*x2 + 6*x3 + 8*x4 + 6*x5 + 8*x6 + 8*x7 = 4
# 1*x1 + 2*x2 + 1*x3 + 9*x4 + 1*x5 + 5*x6 + 7*x7 = 6
# 9*x1 + 4*x2 + 3*x3 + 2*x4 + 7*x5 + 10*x6 + 10*x7 = 8
# 7*x1 + 8*x2 + 5*x3 + 7*x4 + 4*x5 + 7*x6 + 8*x7 = 5

# initialize the matrix
A = np.array([[ 3,  8,  8,  8,  8,  5,  6],
       [ 7,  6,  2,  1,  1,  4,  1],
       [10, 10,  5,  2,  3,  2,  9],
       [10,  6,  6,  8,  6,  8,  8],
       [ 1,  2,  1,  9,  1,  5,  7],
       [ 9,  4,  3,  2,  7, 10, 10],
       [ 7,  8,  5,  7,  4,  7,  8]])

# initialize the RHS vector
b = np.array([4, 4, 5, 4, 6, 8, 5])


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


