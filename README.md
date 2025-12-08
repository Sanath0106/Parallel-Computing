# Parallel Computing Programs - Lab Manual

## Prerequisites

### Ubuntu/WSL Installation
```bash
# Install GCC with OpenMP support
sudo apt update
sudo apt install build-essential

# Install MPI (for programs 7, 8, 9)
sudo apt install openmpi-bin openmpi-common libopenmpi-dev
```
### Fedora Installation
```bash
sudo dnf groupinstall "Development Tools"
sudo dnf install openmpi openmpi-devel
export PATH=$PATH:/usr/lib64/openmpi/bin
```

## Program 1: Matrix-Vector Multiplication

### Description
This program performs parallel matrix-vector multiplication (y = A × x) using OpenMP. The computation is parallelized across rows, where each thread computes one or more rows of the result vector independently.

### Program Name
`matrix_vector_mult.c`

### Code
```c
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main() {
    int n;
    printf("Enter size of matrix/vector (n): ");
    scanf("%d", &n);

    // Dynamically allocate memory
    double **A = (double **)malloc(n * sizeof(double *));
    double *x = (double *)malloc(n * sizeof(double));
    double *y = (double *)malloc(n * sizeof(double));

    for (int i = 0; i < n; i++) {
        A[i] = (double *)malloc(n * sizeof(double));
    }

    // Initialize matrix A and vector x
    printf("Enter elements of matrix A (%d x %d):\n", n, n);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            scanf("%lf", &A[i][j]);

    printf("Enter elements of vector x (%d elements):\n", n);
    for (int i = 0; i < n; i++)
        scanf("%lf", &x[i]);

    // Matrix-vector multiplication: y = A * x
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        y[i] = 0.0;
        for (int j = 0; j < n; j++) {
            y[i] += A[i][j] * x[j];
        }
    }

    // Output result
    printf("Result vector y = A * x:\n");
    for (int i = 0; i < n; i++)
        printf("%lf\n", y[i]);

    // Free memory
    for (int i = 0; i < n; i++)
        free(A[i]);
    free(A);
    free(x);
    free(y);

    return 0;
}
```

### How to Run
```bash
gcc matrix_vector_mult.c -fopenmp -O2 -o matrix_vector_mult
./matrix_vector_mult
```

### Output
```
Enter size of matrix/vector (n): 3
Enter elements of matrix A (3 x 3):
1 2 3
4 5 6
7 8 9
Enter elements of vector x (3 elements):
1 1 1
Result vector y = A * x:
6.000000
15.000000
24.000000
```

---

## Program 2: Shopping Bill Calculation

### Description
This program simulates a parallel shopping bill calculation system where different sections (Clothing, Gaming, Grocery, Stationery) are processed simultaneously using OpenMP. Each section's total is calculated in parallel, then combined for the final bill amount.

### Program Name
`shopping_bill.c`

### Code
```c
#include <stdio.h>
#include <omp.h>

#define NUM_SECTIONS 4

int main() {
    // Simulated item prices in each section
    double clothing[] = {49.99, 89.50, 25.00};         // 3 items
    double gaming[] = {59.99, 299.99};                 // 2 items
    double grocery[] = {3.99, 2.50, 1.25, 6.75};        // 4 items
    double stationery[] = {1.00, 2.50};                // 2 items

    // Array of pointers to sections and their sizes
    double* sections[NUM_SECTIONS] = {clothing, gaming, grocery, stationery};
    int section_sizes[NUM_SECTIONS] = {3, 2, 4, 2};

    double section_totals[NUM_SECTIONS] = {0.0};
    double final_total = 0.0;

    // Parallel processing of sections
    #pragma omp parallel for
    for (int i = 0; i < NUM_SECTIONS; i++) {
        double subtotal = 0.0;
        for (int j = 0; j < section_sizes[i]; j++) {
            subtotal += sections[i][j];
        }
        section_totals[i] = subtotal;
    }

    // Sum all section totals serially
    for (int i = 0; i < NUM_SECTIONS; i++) {
        final_total += section_totals[i];
    }
    // Output
    printf("Section-wise totals:\n");
    printf("Clothing: $%.2f\n", section_totals[0]);
    printf("Gaming: $%.2f\n", section_totals[1]);
    printf("Grocery: $%.2f\n", section_totals[2]);
    printf("Stationery: $%.2f\n", section_totals[3]);

    printf("\nFinal Bill Amount: $%.2f\n", final_total);

    return 0;
}
```

### How to Run
```bash
gcc shopping_bill.c -fopenmp -O2 -o shopping_bill
./shopping_bill
```

### Output
```
Section-wise totals:
Clothing: $164.49
Gaming: $359.98
Grocery: $14.49
Stationery: $3.50

Final Bill Amount: $542.46
```

---

## Program 3: Pi Calculation using Numerical Integration

### Description
This program computes the value of Pi using numerical integration with parallel processing. It uses the formula π = 4 × ∫(1/(1+x²))dx from 0 to 1, employing OpenMP to parallelize the computation across multiple threads with atomic operations for accumulation.

### Program Name
`pi_calculation.c`

### Code
```c
#include <stdio.h>
#include <omp.h>

int main() {
    long num_steps = 100000000; // More steps = more accurate
    double step = 1.0 / (double)num_steps;
    double sum = 0.0;

    double start_time = omp_get_wtime();

    // Parallel region with reduction
    #pragma omp parallel
    {
        double x;
        double local_sum = 0.0;

        #pragma omp for
        for (long i = 0; i < num_steps; i++) {
            x = (i + 0.5) * step;
            local_sum += 1.0 / (1.0 + x * x);
        }

        #pragma omp atomic
        sum += local_sum;
    }

    double pi = 4.0 * step * sum;

    double end_time = omp_get_wtime();

    printf("Computed value of Pi = %.15f\n", pi);
    printf("Execution Time = %f seconds\n", end_time - start_time);

    return 0;
}
```

### How to Run
```bash
gcc pi_calculation.c -fopenmp -O2 -o pi_calculation
./pi_calculation
```

### Output
```
Computed value of Pi = 3.141592653589816
Execution Time = 0.102823 seconds
```

---

## Program 4: Fibonacci Series Generator

### Description
This program generates and displays the Fibonacci series using OpenMP parallel sections. One section generates the Fibonacci numbers while another section waits and prints them, demonstrating thread synchronization and the producer-consumer pattern.

### Program Name
`fibonacci_generator.c`

### Code
```c
#include <stdio.h>
#include <omp.h>

#define MAX_SIZE 100

int fib[MAX_SIZE];      // Shared array to store Fibonacci numbers
int n = 0;              // Total numbers to generate
int ready = 0;          // Synchronization flag

int main() {
    printf("Enter number of Fibonacci terms to generate: ");
    scanf("%d", &n);

    if (n > MAX_SIZE) {
        printf("Limit exceeds maximum supported size (%d).\n", MAX_SIZE);
        return 1;
    }

    // Set number of threads (2: one for generating, one for printing)
    omp_set_num_threads(2);

    #pragma omp parallel sections shared(fib, ready, n)
    {
        // Section 1: Generate Fibonacci numbers
        #pragma omp section
        {
            fib[0] = 0;
            if (n > 1) fib[1] = 1;

            for (int i = 2; i < n; i++) {
                fib[i] = fib[i - 1] + fib[i - 2];
            }

            // Signal that generation is complete
            #pragma omp flush
            ready = 1;
            #pragma omp flush(ready)
        }

        // Section 2: Print Fibonacci numbers
        #pragma omp section
        {
            // Wait until generation is complete
            while (1) {
                #pragma omp flush(ready)
                if (ready)
                    break;
            }

            // Print the series
            printf("Fibonacci Series (%d terms):\n", n);
            for (int i = 0; i < n; i++) {
                printf("%d ", fib[i]);
            }
            printf("\n");
        }
    }

    return 0;
}
```

### How to Run
```bash
gcc fibonacci_generator.c -fopenmp -O2 -o fibonacci_generator
./fibonacci_generator
```

### Output
```
Enter number of Fibonacci terms to generate: 5
Fibonacci Series (5 terms):
0 1 1 2 3
```

---

## Program 5: Highest CGPA Finder

### Description
This program finds the student with the highest CGPA from a list of students using parallel search with OpenMP. Each thread searches a portion of the array and uses critical sections to safely update the global maximum.

### Program Name
`highest_cgpa.c`

### Code
```c
#include <stdio.h>
#include <omp.h>

#define MAX_STUDENTS 100

int main() {
    int n;
    double cgpas[MAX_STUDENTS];
    int max_index = 0;
    double max_cgpa = 0.0;

    // Input number of students
    printf("Enter number of students: ");
    scanf("%d", &n);

    if (n > MAX_STUDENTS || n <= 0) {
        printf("Invalid number of students.\n");
        return 1;
    }

    // Input CGPAs
    printf("Enter CGPAs of %d students:\n", n);
    for (int i = 0; i < n; i++) {
        printf("Student %d: ", i + 1);
        scanf("%lf", &cgpas[i]);
    }

    // Parallel search for highest CGPA
    #pragma omp parallel
    {
        double local_max = 0.0;
        int local_index = 0;

        #pragma omp for
        for (int i = 0; i < n; i++) {
            if (cgpas[i] > local_max) {
                local_max = cgpas[i];
                local_index = i;
            }
        }

        #pragma omp critical
        {
            if (local_max > max_cgpa) {
                max_cgpa = local_max;
                max_index = local_index;
            }
        }
    }

    // Output the result
    printf("\nStudent with the highest CGPA:\n");
    printf("Student %d with CGPA = %.2f\n", max_index + 1, max_cgpa);

    return 0;
}
```

### How to Run
```bash
gcc highest_cgpa.c -fopenmp -O2 -o highest_cgpa
./highest_cgpa
```

### Output
```
Enter number of students: 3
Enter CGPAs of 3 students:
Student 1: 8.5
Student 2: 3.4
Student 3: 9.0

Student with the highest CGPA:
Student 3 with CGPA = 9.00
```

---

## Program 6: Matrix Multiplication Performance Comparison

### Description
This program compares sequential and parallel matrix multiplication performance. It measures execution time for both approaches and calculates the speedup achieved through parallelization using OpenMP's collapse clause for nested loops.

### Program Name
`matrix_mult_performance.c`

### Code
```c
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>

// Function to allocate and initialize matrices
void initialize_matrix(double **matrix, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            matrix[i][j] = rand() % 10;  // Small random numbers
}

// Function to allocate a square matrix
double **allocate_matrix(int n) {
    double **matrix = (double **)malloc(n * sizeof(double *));
    for (int i = 0; i < n; i++)
        matrix[i] = (double *)malloc(n * sizeof(double));
    return matrix;
}

// Function to free a square matrix
void free_matrix(double **matrix, int n) {
    for (int i = 0; i < n; i++)
        free(matrix[i]);
    free(matrix);
}

// Sequential matrix multiplication
void multiply_sequential(double **A, double **B, double **C, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            C[i][j] = 0;
            for (int k = 0; k < n; k++)
                C[i][j] += A[i][k] * B[k][j];
        }
}

// Parallel matrix multiplication
void multiply_parallel(double **A, double **B, double **C, int n) {
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            C[i][j] = 0;
            for (int k = 0; k < n; k++)
                C[i][j] += A[i][k] * B[k][j];
        }
}

int main() {
    int n;
    printf("Enter matrix size (e.g. 1000, 2000, 3000): ");
    scanf("%d", &n);

    // Seed RNG
    srand(time(NULL));

    // Allocate matrices
    double **A = allocate_matrix(n);
    double **B = allocate_matrix(n);
    double **C_seq = allocate_matrix(n);
    double **C_par = allocate_matrix(n);

    // Initialize input matrices
    initialize_matrix(A, n);
    initialize_matrix(B, n);

    // Sequential multiplication
    double start_seq = omp_get_wtime();
    multiply_sequential(A, B, C_seq, n);
    double end_seq = omp_get_wtime();

    // Parallel multiplication
    double start_par = omp_get_wtime();
    multiply_parallel(A, B, C_par, n);
    double end_par = omp_get_wtime();

    // Compare results (optional, for correctness)
    int correct = 1;
    for (int i = 0; i < n && correct; i++)
        for (int j = 0; j < n; j++)
            if (C_seq[i][j] != C_par[i][j]) {
                correct = 0;
                break;
            }

    printf("\nMatrix size: %dx%d\n", n, n);
    printf("Sequential Time: %.4f seconds\n", end_seq - start_seq);
    printf("Parallel Time:   %.4f seconds\n", end_par - start_par);
    printf("Speedup:         %.2fx\n", (end_seq - start_seq) / (end_par - start_par));
    printf("Result match:    %s\n", correct ? "YES" : "NO");

    // Cleanup
    free_matrix(A, n);
    free_matrix(B, n);
    free_matrix(C_seq, n);
    free_matrix(C_par, n);

    return 0;
}
```

### How to Run
```bash
gcc matrix_mult_performance.c -fopenmp -O2 -o matrix_mult_performance
./matrix_mult_performance
```

### Output
```
Enter matrix size (e.g. 1000, 2000, 3000): 1000

Matrix size: 1000x1000
Sequential Time: 4.2761 seconds
Parallel Time:   2.2021 seconds
Speedup:         1.94x
Result match:    YES
```

---

## Program 7: Mango Picking Robots

### Description
This program simulates multiple robots picking mangoes in parallel using MPI. Each process (robot) picks a random number of mangoes, and MPI_Reduce is used to compute the total mangoes picked by all robots.

### Program Name
`mango_robots_mpi.c`

### Code
```c
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <time.h>

int main(int argc, char *argv[]) {
    int rank, size;
    int local_mangoes = 0, total_mangoes = 0;

    // Initialize MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); // Process ID (robot ID)
    MPI_Comm_size(MPI_COMM_WORLD, &size); // Total robots

    // Seed random number generator differently in each process
    srand(time(NULL) + rank);

    // Each robot picks between 10 to 50 mangoes
    local_mangoes = (rand() % 41) + 10;

    printf("Robot %d picked %d mangoes.\n", rank, local_mangoes);

    // Reduce all local mangoes to total_mangoes on rank 0
    MPI_Reduce(&local_mangoes, &total_mangoes, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    // Rank 0 prints the total
    if (rank == 0) {
        printf("\nTotal mangoes picked by %d robots: %d\n", size, total_mangoes);
    }

    // Finalize MPI
    MPI_Finalize();
    return 0;
}
```

### How to Run
```bash
mpicc mango_robots_mpi.c -O2 -o mango_robots_mpi
mpirun -np 4 ./mango_robots_mpi
```

### Output
```
Robot 0 picked 21 mangoes.
Robot 1 picked 14 mangoes.
Robot 2 picked 21 mangoes.
Robot 3 picked 18 mangoes.

Total mangoes picked by 4 robots: 74
```

---

## Program 8: MPI Blocking vs Non-Blocking Communication

### Description
This program demonstrates the difference between blocking (MPI_Send/MPI_Recv) and non-blocking (MPI_Isend/MPI_Irecv) communication patterns in MPI. Processes 0-1 use blocking communication while processes 2-3 use non-blocking communication.

### Program Name
`mpi_blocking_nonblocking.c`

### Code
```c
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    int msg;

    MPI_Init(&argc, &argv);                 // Initialize MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);  // Get current process ID
    MPI_Comm_size(MPI_COMM_WORLD, &size);  // Get total number of processes

    if (size < 4) {
        if (rank == 0) {
            printf("Please run with at least 4 processes.\n");
        }
        MPI_Finalize();
        return 1;
    }

    // Blocking Send/Recv between process 0 and 1
    if (rank == 0) {
        msg = 100;
        printf("Process 0 (blocking) sending message: %d to Process 1\n", msg);
        MPI_Send(&msg, 1, MPI_INT, 1, 0, MPI_COMM_WORLD);  // Blocking send
    }
    else if (rank == 1) {
        MPI_Recv(&msg, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE); // Blocking recv
        printf("Process 1 (blocking) received message: %d from Process 0\n", msg);
    }

    // Non-blocking Send/Recv between process 2 and 3
    if (rank == 2) {
        msg = 200;
        MPI_Request request;
        printf("Process 2 (non-blocking) initiating send of message: %d to Process 3\n", msg);
        MPI_Isend(&msg, 1, MPI_INT, 3, 1, MPI_COMM_WORLD, &request); // Non-blocking send
        MPI_Wait(&request, MPI_STATUS_IGNORE);  // Wait for send to complete
    }
    else if (rank == 3) {
        MPI_Request request;
        printf("Process 3 (non-blocking) initiating receive from Process 2\n");
        MPI_Irecv(&msg, 1, MPI_INT, 2, 1, MPI_COMM_WORLD, &request); // Non-blocking recv
        MPI_Wait(&request, MPI_STATUS_IGNORE);  // Wait for receive to complete
        printf("Process 3 (non-blocking) received message: %d from Process 2\n", msg);
    }

    MPI_Finalize(); // Finalize MPI
    return 0;
}
```

### How to Run
```bash
mpicc mpi_blocking_nonblocking.c -O2 -o mpi_blocking_nonblocking
mpirun -np 4 ./mpi_blocking_nonblocking
```

### Output
```
Process 0 (blocking) sending message: 100 to Process 1
Process 1 (blocking) received message: 100 from Process 0
Process 2 (non-blocking) initiating send of message: 200 to Process 3
Process 3 (non-blocking) initiating receive from Process 2
Process 3 (non-blocking) received message: 200 from Process 2
```

---

## Program 9: Sum of Squares using MPI Collective Operations

### Description
This program demonstrates MPI collective operations (Broadcast, Scatter, Gather, Reduce) by distributing array elements across processes, computing their squares in parallel, gathering results, and calculating the sum of squares.

### Program Name
`sum_of_squares_mpi.c`

### Code
```c
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char* argv[]) {
    int rank, size, i;
    int n = 4; // total elements
    int data[4] = {1, 2, 3, 4};
    int recv;
    int squared;
    int gathered[4];
    int total_sum;

    MPI_Init(&argc, &argv); // Initialize MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); // Get current process ID
    MPI_Comm_size(MPI_COMM_WORLD, &size); // Get total number of processes

    if (size != n) {
        if (rank == 0) {
            printf("Run with exactly %d processes.\n", n);
        }
        MPI_Finalize();
        return 0;
    }

    // Broadcast n to all processes
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Scatter the array to all processes
    MPI_Scatter(data, 1, MPI_INT, &recv, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Each process squares its received value
    squared = recv * recv;

    // Gather the squared results to root process
    MPI_Gather(&squared, 1, MPI_INT, gathered, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Reduce to calculate sum of squares
    MPI_Reduce(&squared, &total_sum, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    // Print results at root
    if (rank == 0) {
        printf("Squared values: ");
        for (i = 0; i < n; i++) {
            printf("%d ", gathered[i]);
        }
        printf("\nSum of squares = %d\n", total_sum);
    }

    MPI_Finalize(); // Finalize MPI
    return 0;
}
```

### How to Run
```bash
mpicc sum_of_squares_mpi.c -O2 -o sum_of_squares_mpi
mpirun -np 4 ./sum_of_squares_mpi
```

### Output
```
Squared values: 1 4 9 16
Sum of squares = 30
```

---

## Quick Compilation Reference

### Compile All OpenMP Programs
```bash
gcc matrix_vector_mult.c -fopenmp -O2 -o matrix_vector_mult
gcc shopping_bill.c -fopenmp -O2 -o shopping_bill
gcc pi_calculation.c -fopenmp -O2 -o pi_calculation
gcc fibonacci_generator.c -fopenmp -O2 -o fibonacci_generator
gcc highest_cgpa.c -fopenmp -O2 -o highest_cgpa
gcc matrix_mult_performance.c -fopenmp -O2 -o matrix_mult_performance
```

### Compile All MPI Programs
```bash
mpicc mango_robots_mpi.c -O2 -o mango_robots_mpi
mpicc mpi_blocking_nonblocking.c -O2 -o mpi_blocking_nonblocking
mpicc sum_of_squares_mpi.c -O2 -o sum_of_squares_mpi
```

---

## Notes

- **OpenMP Programs (1-6):** Shared-memory parallelism for multi-core systems
- **MPI Programs (7-9):** Distributed-memory parallelism for clusters
- Control OpenMP threads: `export OMP_NUM_THREADS=4`
- `scanf` warnings can be safely ignored in these educational programs

---

**Author:** Sanath R
