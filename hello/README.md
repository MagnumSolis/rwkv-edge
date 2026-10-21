# hello/ — verified QNN/Hexagon sandbox (Oct 12, 2026)

Hand-built MatMul ONNX graph A[1,16]·W[16,8]→Y[1,8], compiled for SM8845 and executed
on the OnePlus 15R Hexagon v81 NPU. Output matched the NumPy reference bit-for-bit.

The concrete artifacts (input_raw.bin, input_list.txt, generated out.cpp / out_net.json /
out.bin) are build outputs covered by .gitignore and are not tracked. Regenerate locally:

    # 1. build the ONNX graph (python + onnx helper)
    # 2. snpe-onnx-to-dlc --input_network matmul.onnx -o matmul.dlc        (see AGENTS.md step A)
    # 3. qnn-context-binary-generator ...                                   (see AGENTS.md step B)
    # 4. adb push + qnn-net-run --retrieve_context                           (see AGENTS.md step C)

Verified input: 16 float32 values, raw little-endian binary, 64 bytes
(numpy .tobytes()); input_list.txt line 1 = "# A", line 2 = filename.
