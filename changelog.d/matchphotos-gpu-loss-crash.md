Fixed

- **GPU: crash after the GPU stops responding.** When a device-lost or fence timeout
  ended a GPU batch (seen as a SIGSEGV in MatchPhotos on a software Vulkan driver),
  the fallback unwind freed buffers and images, and then the device, while the
  driver's worker threads could still be reading them. Memory the queue is not
  confirmed to be done with is now parked until the device is idle and is left
  allocated when it never goes idle, so the CPU fallback finishes with the same
  results as a CPU-only run. The brute-force matcher no longer sends work to a
  software Vulkan driver (it runs on the same CPU, slower; on a hosted runner it
  stopped signalling fences and stalled MatchPhotos for ten minutes). The docs showcase workflow now runs the pipeline on
  the CPU and fails the job when a pipeline step fails.
