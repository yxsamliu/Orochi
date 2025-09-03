#include <Orochi/Orochi.h>
#include <Test/Common.h> // for ERROR_CHECK and getApiType
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

// Match your scenario
#ifndef MAX_JOB_TYPES
#define MAX_JOB_TYPES 32
#endif

#ifndef QUEUE_CAPACITY
#define QUEUE_CAPACITY 4096
#endif

// Launch configuration
constexpr int BLOCKS = 960;
constexpr int THREADS = 32;			// assume wave/warp size 32
constexpr int JOB_GRANULARITY = 32; // variant 2 uses 32 here

// Host-side JobQueue (must match device layout/defines exactly)
template<typename T>
struct JobQueueHost
{
	uint32_t dequeued_head; // incremented by consumers
	uint32_t enqueued_tail; // set by producer
	uint32_t capacity;		// ring buffer capacity
	T jobs[QUEUE_CAPACITY];
};

// Device code to be JIT-compiled with orortc
static const char* kDeviceSource = R"(

#ifndef MAX_JOB_TYPES
#define MAX_JOB_TYPES 32
#endif

#ifndef QUEUE_CAPACITY
#define QUEUE_CAPACITY 4096
#endif

typedef int T;

// Device JobQueue (layout must match host)
template <typename U>
struct JobQueue {
    unsigned int dequeued_head;
    unsigned int enqueued_tail;
    unsigned int capacity;
    U jobs[QUEUE_CAPACITY];
};

// Variant number two (correct), specialized to T=int and jobGranularity=32
__device__ __forceinline__ int dequeueWgConsumersOnly(JobQueue<T>* qs,
                                                      const int laneIdx,
                                                      T& jobOut,
                                                      int& jobIdx,
                                                      int& jobsLeft)
{
    unsigned int job_head;
    const int nJobs = 32; // jobGranularity = 32

    // Fast path
    {
        jobIdx = blockIdx.x % MAX_JOB_TYPES;
        JobQueue<T>* q = &qs[jobIdx];
        unsigned int head = 0;
        unsigned int jobCount = 0;
        const int controlThreadIdx = 0;

        if (laneIdx == controlThreadIdx) {
            head = atomicAdd(&(q->dequeued_head), (unsigned int)nJobs);
            unsigned int tail = q->enqueued_tail;
            jobCount = (tail > head) ? (tail - head) : 0;
        }

        // Broadcast jobCount
        jobCount = __shfl(jobCount, controlThreadIdx);

        if ((unsigned int)nJobs <= jobCount) {
            jobsLeft = 1;
            // Broadcast head
            job_head = __shfl(head, controlThreadIdx);

            // Each lane picks one job from the reserved window
            jobOut = q->jobs[(job_head + (unsigned int)laneIdx) % q->capacity];
            return nJobs;
        }
    }

    jobsLeft = 0;
    return 0;
}

extern "C" __global__
void DequeueKernelInt32(struct JobQueue<T>* qs) {
    const int lane = threadIdx.x;
    int jobIdx = -1;
    int jobsLeft = 0;
    T jobOut = 0;
    (void)dequeueWgConsumersOnly(qs, lane, jobOut, jobIdx, jobsLeft);
}

)";

int main( int argc, char** argv )
{
	bool testErrorFlag = false;
	// Select backend (HIP/CUDA) via command-line, like in Orochi samples
	oroApi api = getApiType( argc, argv );

	// Initialize Orochi: note the signature is (api, flags)
	int init = oroInitialize( api, 0 );
	if( init != 0 )
	{
		printf( "initialization failed\n" );
		return -1;
	}
	printf( ">> executing on %s\n", ( api == ORO_API_HIP ) ? "hip" : "cuda" );

	// Create context and get device
	ERROR_CHECK( oroInit( 0 ) );
	oroDevice device = 0;
	ERROR_CHECK( oroDeviceGet( &device, 0 ) );
	oroCtx ctx = nullptr;
	ERROR_CHECK( oroCtxCreate( &ctx, 0, device ) );

	// Optional: print device properties
	{
		oroDeviceProp props{};
		ERROR_CHECK( oroGetDeviceProperties( &props, device ) );
		printf( "executing on %s (%s)\n", props.name, props.gcnArchName );
		int drv = 0;
		ERROR_CHECK( oroDriverGetVersion( &drv ) );
		printf( "running on driver: %d\n", drv );
	}

	// Runtime-compile the device code with orortc
	oroFunction function;
	{
		const char* funcName = "DequeueKernelInt32";
		orortcProgram prog = nullptr;

		ERROR_CHECK( orortcCreateProgram( &prog, kDeviceSource, "dequeue_kernel.cu", 0, nullptr, nullptr ) );

		std::vector<const char*> opts;
		opts.push_back( "--std=c++14" );
		// Pass our constants to ensure host/device match
		opts.push_back( "-DMAX_JOB_TYPES=32" );
		opts.push_back( "-DQUEUE_CAPACITY=4096" );

		orortcResult comp = orortcCompileProgram( prog, (int)opts.size(), opts.data() );
		if( comp != ORORTC_SUCCESS )
		{
			std::puts( "orortcCompileProgram FAILED, log:" );
			size_t logSize = 0;
			orortcGetProgramLogSize( prog, &logSize );
			if( logSize )
			{
				std::string log( logSize, '\0' );
				orortcGetProgramLog( prog, &log[0] );
				std::puts( log.c_str() );
			}
			else
			{
				std::puts( "<NO LOG GENERATED>" );
			}
			return -1;
		}

		size_t codeSize = 0;
		ERROR_CHECK( orortcGetCodeSize( prog, &codeSize ) );
		std::vector<char> codec( codeSize );
		ERROR_CHECK( orortcGetCode( prog, codec.data() ) );
		ERROR_CHECK( orortcDestroyProgram( &prog ) );

		oroModule module;
		ERROR_CHECK( oroModuleLoadData( &module, codec.data() ) );
		ERROR_CHECK( oroModuleGetFunction( &function, module, funcName ) );
	}

	// Prepare host-side queues
	using T = int;
	std::vector<JobQueueHost<T>> hqs( MAX_JOB_TYPES );
	for( int i = 0; i < MAX_JOB_TYPES; ++i )
	{
		hqs[i].dequeued_head = 0;
		hqs[i].enqueued_tail = 2000; // enough to satisfy all reservations
		hqs[i].capacity = QUEUE_CAPACITY;
		for( int j = 0; j < QUEUE_CAPACITY; ++j )
		{
			hqs[i].jobs[j] = i * 100000 + j;
		}
	}

	// Device allocation and H2D copy
	void* dqs = nullptr;
	size_t bytes = sizeof( JobQueueHost<T> ) * MAX_JOB_TYPES;
	ERROR_CHECK( oroMalloc( (oroDeviceptr*)&dqs, bytes ) );
	ERROR_CHECK( oroMemcpyHtoD( (oroDeviceptr)dqs, hqs.data(), bytes ) );

	// Launch kernel
	oroStream stream;
	ERROR_CHECK( oroStreamCreate( &stream ) );

	// Optional timing
	oroEvent start, stop;
	ERROR_CHECK( oroEventCreateWithFlags( &start, 0 ) );
	ERROR_CHECK( oroEventCreateWithFlags( &stop, 0 ) );
	ERROR_CHECK( oroEventRecord( start, stream ) );

	void* args[] = { &dqs };
	ERROR_CHECK( oroModuleLaunchKernel( function, BLOCKS, 1, 1, // grid
										THREADS, 1, 1,			// block
										0,						// sharedMemBytes
										stream, (void**)args, nullptr ) );

	ERROR_CHECK( oroEventRecord( stop, stream ) );
	ERROR_CHECK( oroDeviceSynchronize() );

	// Copy back results
	ERROR_CHECK( oroMemcpyDtoH( hqs.data(), (oroDeviceptr)dqs, bytes ) );

	// Verify dequeued_head (expected 960 for each queue)
	bool ok = true;
	for( int i = 0; i < MAX_JOB_TYPES; ++i )
	{
		uint32_t head = hqs[i].dequeued_head;
		std::printf( "Queue %2d: dequeued_head = %u (expected 960)\n", i, head );
		if( head != 960u ) ok = false;
	}

	float ms = 0.0f;
	ERROR_CHECK( oroEventElapsedTime( &ms, start, stop ) );
	std::printf( ">> kernel - %.5f ms\n", ms );

	// Cleanup
	ERROR_CHECK( oroEventDestroy( start ) );
	ERROR_CHECK( oroEventDestroy( stop ) );
	ERROR_CHECK( oroStreamDestroy( stream ) );
	ERROR_CHECK( oroFree( (oroDeviceptr)dqs ) );

	std::printf( "Result: %s\n", ok ? "PASS" : "FAIL" );
	return ok ? 0 : -1;
}
