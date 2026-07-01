import numpy as np

# Example:
# 2x1 -x2  +0   = 7
# -x1 +2x2 -x3  = 1
# 0   -x2  +2x3 = 1
# iteration = 14 and x0 = [0, 0, 0]


# initialize the matrix
A = np.array([[2, -1, 0],
              [-1, 2, -1],
              [0, -1, 2]])

# initialize the RHS vector
b = np.array([7, 1, 1])

# Initial guess
x0 = np.array([0, 0, 0])

# Number of iterations for the Jacobi method
iteration = 14

def JacobiMethod(A, b, x0, itr):
    # Check if the input matrix A is square
    if A.shape[0] != A.shape[1]:
        print("Matrix A must be square.")
        return
    
    # Check if the dimensions of A and b are compatible
    if A.shape[0] != len(b) or A.shape[0] != len(x0):
        print("Dimensions of A, b, and x0 are not compatible.")
        return
    
    n = x0.size
    x_old = x0
    
    # Print the initial guess
    print(f"iteration 0: {x0}")
    
    for k in range(1, itr + 1):
        x_new = np.zeros(n)
        
        for j in range(n):
            sum = 0
            
            for i in range(n):
                if j != i:
                    sum += A[j, i] * x_old[i]
                    
            x_new[j] = (b[j] - sum) / A[j, j]
            
        # Print the solution vector at each iteration
        print(f"iteration {k}: {x_new}")
        
        # Update the solution vector for the next iteration
        x_old = x_new
     
            
JacobiMethod(A, b, x0, iteration)
    
    
    