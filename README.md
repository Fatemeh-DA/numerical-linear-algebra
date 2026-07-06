# Numerical Linear Algebra

A collection of implementations of fundamental numerical linear algebra algorithms developed as part of a university Numerical Linear Algebra course.

## Algorithms

- Eigenvalue computation (Faddeev–LeVerrier algorithm)
- Gaussian Elimination with partial pivoting
- Jacobi Iterative Method
- Successive Over-Relaxation (SOR)

## Topics Covered

- Direct methods for solving linear systems
- Iterative methods
- Eigenvalue computation
- Numerical verification using NumPy

## Repository Structure

```text
numerical-linear-algebra/
│
├── .gitignore
├── README.md
├── requirements.txt
│
├── eigenvalue/
│   └── eigenvalue.ipynb
│
├── gaussian_elimination/
│   └── gaussian_elimination.ipynb
│
├── jacobi_method/
│   └── jacobi_method.ipynb
│
└── sor_method/
    └── sor_method.ipynb
```

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```