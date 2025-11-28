#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>
#include <mpi.h>
#include <string.h>

#undef CUDA_CHECK
#define CUDA_CHECK(call)                                         \
    do {                                                         \
        cudaError_t _e = (call);                                 \
        if (_e != cudaSuccess) {                                 \
            fprintf(stderr, "CUDA error %s at %s:%d\n",          \
                    cudaGetErrorString(_e), __FILE__, __LINE__); \
            nvshmem_global_exit((int)_e);                        \
        }                                                        \
    } while (0)


#undef MPI_CHECK
#define MPI_CHECK(call)                                  \
    do {                                                 \
        int _e = (call);                                 \
        if (_e != MPI_SUCCESS) {                         \
            fprintf(stderr, "MPI error %d at %s:%d\n",   \
                    _e, __FILE__, __LINE__);             \
            MPI_Abort(MPI_COMM_WORLD, _e);               \
        }                                                \
    } while (0)


#undef ALLOC_CHECK
#define ALLOC_CHECK(call)                               \
    do {                                                  \
        void* _e = (call);                                  \
        if (_e == 0) {                                    \
            fprintf(stderr, "ALLOC error at %s:%d\n",\
                    __FILE__, __LINE__);              \
            nvshmem_global_exit(-1);                 \
        }                                                 \
    } while (0)

#undef NVSHMEM_CHECK
#define NVSHMEM_CHECK(call)                               \
    do {                                                  \
        int _e = (call);                                  \
        if (_e != 0) {                                    \
            fprintf(stderr, "NVSHMEM error %d at %s:%d\n",\
                    _e, __FILE__, __LINE__);              \
            nvshmem_global_exit((int)_e);                 \
        }                                                 \
    } while (0)

typedef void (*launch_kernel_fn_t)(cudaStream_t);


int nvshmem_setup(int argc, char *argv[], launch_kernel_fn_t launch) {

    // Begin initialization
    int rank, nranks;

    MPI_CHECK(MPI_Init(&argc, &argv));
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &nranks));

    nvshmemx_init_attr_t attr;
    memset(&attr, 0, sizeof(attr));
    MPI_Comm comm = MPI_COMM_WORLD;
    attr.mpi_comm = &comm;
    MPI_CHECK(nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr));

    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();
    int mype_node = nvshmem_team_my_pe(NVSHMEMX_TEAM_NODE);

    int ndevices;
    CUDA_CHECK(cudaGetDeviceCount(&ndevices));

    if (mype_node >= ndevices) {
        fprintf(stderr, "Rank %d: mype_node=%d >= ndevices=%d\n", rank, mype_node, ndevices);
        nvshmem_global_exit(-1);
    }

    if (npes != nranks) {
        fprintf(stderr, "Mismatch: NVSHMEM npes=%d, nranks=%d\n", npes, nranks);
        nvshmem_global_exit(-1);
    }

    if (mype != rank) {
        fprintf(stderr, "Mismatch: NVSHMEM mype=%d, rank=%d\n", mype, rank);
        nvshmem_global_exit(-1);
    }

    CUDA_CHECK(cudaSetDevice(mype_node));
    // End initialization


    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    launch(stream);

    CUDA_CHECK(cudaStreamDestroy(stream));

    nvshmem_finalize();
    MPI_CHECK(MPI_Finalize());
    return 0;
}
