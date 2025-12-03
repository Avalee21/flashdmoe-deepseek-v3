#include "nvshmem_setup.cuh"
#include <unistd.h>

void launch_minimal_test(cudaStream_t stream) {
    int rank = nvshmem_my_pe();
    int world_size = nvshmem_n_pes();
    
    printf("Rank %d of %d: NVSHMEM initialized\n", rank, world_size);
    
    int* symmetric_data = (int*)nvshmem_malloc(world_size * sizeof(int));
    
    if (!symmetric_data) {
        printf("Rank %d: nvshmem_malloc failed!\n", rank);
        nvshmem_global_exit(1);
        return;
    }
    
    int value = rank * 100;
    CUDA_CHECK(cudaMemcpy(&symmetric_data[rank], &value, sizeof(int), 
                         cudaMemcpyHostToDevice));
    
    nvshmem_barrier_all();
    
    int next_rank = (rank + 1) % world_size;
    int my_value = rank * 1000;
    
    nvshmem_int_p(&symmetric_data[rank], my_value, next_rank);
    nvshmem_fence();
    
    nvshmem_barrier_all();
    
    int prev_rank = (rank - 1 + world_size) % world_size;
    int received;
    CUDA_CHECK(cudaMemcpy(&received, &symmetric_data[prev_rank], sizeof(int),
                         cudaMemcpyDeviceToHost));
    
    int expected = prev_rank * 1000;
    printf("Rank %d: Received %d from rank %d (expected %d) - %s\n",
           rank, received, prev_rank, expected,
           (received == expected) ? "PASS" : "FAIL");
    
    nvshmem_free(symmetric_data);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

int main(int argc, char** argv) {
    return nvshmem_setup(argc, argv, launch_minimal_test);
}