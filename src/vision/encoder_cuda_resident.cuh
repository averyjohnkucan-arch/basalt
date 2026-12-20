// Device-resident weights for the staged vision tower. Included in CudaEncoder::Impl.
    bool keep_weights_on_device(std::string& e) {
        if (resident_image) return true;
        if (!image || pool) { e = "resident vision requires the staged Qwen4 projector"; return false; }
        if (!create(e)) return false;
        const basalt::core::OnDevice od(device);
        uint8_t* weights = nullptr;
        if (cudaMalloc((void**) &weights, wbytes) != cudaSuccess) {
            e = "out of device memory for the resident vision weights";
            return false;
        }
        const cudaError_t copied = cudaMemcpy(weights, image, wbytes, cudaMemcpyHostToDevice);
        if (copied != cudaSuccess) {
            cudaFree(weights); e = cudaGetErrorString(copied); return false;
        }
        resident_image = weights;
        release_image();
        return true;
    }

    size_t borrowed_weight_bytes() const { return resident_image ? 0 : dev_weights(); }
