# Matrix Multiplication with CUDA

## Commands to build and run

To build the binary (in the CUDA folder):
```bash
make `cat src_todo_T4/OPTIONS.txt`
```

To build the binary with cublas:
```bash
make cublastest=1 `cat src_todo_T4/OPTIONS.txt`
```

To clean the output files of the make command:
```bash
make clean
```

> On the AWS g4dn.xlarge instance run the following command before running any experiments. It sets fixed GPU clock rates to ensure consistent performance
> ```bash
> sudo nvidia-smi -pm 1
> sudo nvidia-smi -ac 5001,1590
> ```
To Run:
```bash
./mmpy `cat src_todo_T4/OPTIONS_RUNTIME.txt` -n 256
```

eg: `chmod +x tools/*`

Find GPU chipset:
```bash
lspci | grep -i --color 'vga\|3d\|2d'
```