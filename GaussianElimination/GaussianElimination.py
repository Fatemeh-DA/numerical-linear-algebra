import numpy as np

# Example:
# 4x1 +2x2 +x3  = 17
# x1  +4x2 +x3  = 12
# x1  +x2  +4x3 = 9 

# initialize the matrix
A = np.array([[4., 2., 1.],
              [1., 4., 1.],
              [1., 1., 4.]])

# initialize the RHS vector
b = np.array([17., 12., 9.])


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


