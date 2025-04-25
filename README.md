# AsymFB

+ [AsymFB](#asymfb)
  + [Usage](#usage)
+ [Initial](#initial)
  + [Initialize Parallel Group](#initialize-parallel-group)
  + [Initialize Model](#initialize-model)
+ [Train](#train)
+ [Model Optimizer and Synchronization](#model-optimizer-and-synchronization)
+ [Idea](#idea)
+ [Split 8 design](#split-8-design)

AsymFB fork from [user11209/Megatron-LLaMA](https://github.com/user11209/Megatron-LLaMA), [paper](https://link.springer.com/chapter/10.1007/978-981-96-2830-8_2)

## Usage
install (at DCU)
```sh
# if the whl package is already
./install.sh local path_to_the_whl
# else download whl package online
./install.sh online_download_url_lists where_to_store_download_pkg
# e.g. , 24043 means /env/24043.txt
./install.sh 24043 /env/24043
```
install (at Others)
```sh
./install.sh force
```

basic
```**sh**
model_parallel_args="
    --split-model-parallel-size 4\8 \
    --manual-pre-post-process \
    --selective-split-parallel \
"
torchrun xxx pretrain_gpt.py $model_parallel_args xxx
```
example
```sh
./run_split <dist_type:split4|tp4|...> <model_type> <microbatch>
./run_common <model_type> <tpsize> <ppsize> <microbatch> <globalbatch> <seqlen>
```

(Some note, not tutorial or intro)
# Initial

## Initialize Parallel Group

4-level parallel group, e.g., 8 GPUs:
- Forward group/device: [0, 1]
- Backward group/device: [2, 3, 4, 5, 6, 7]
- Split group: [0, 1, 2, 3, 4, 5, 6, 7]

## Initialize Model

- If rank is in the forward group ranks list, hold full model weight, initialize the model with chunked attention and chunked MLP. The term `chunked` refers to simulating tensor parallelism on a single GPU by setting the chunk size equal to the tensor parallel size. All weights and operations will be copied chunk size times. Note, for ColumnParallelLinear it is replicated chunk size times. However, for RowParallelLinear, instead of replicating it, a new function called RowChunkedLinear is created. The reason is that we do not need a true reduce operation as in RowParallelLinear but simply sum up the results from the chunked computations of ColumnParallelLinear.
  
- If rank is in the backward group ranks list, hold partial model weight, initialize the model with the Megatron default configuration, which involves parallel attention and parallel MLP, with the world size equal to the tensor parallel size.
  
- If using selective split parallel (set as default), initialize the vocabulary embedding layer with the world size equal to the split group size (8).

Note: In AsymFB, the tensor parallel size equals the size of the backward group.

# Train

With selective split parallel, the preprocess and postprocess steps will be executed on all GPUs, meaning tensor parallelism with the world size equal to the split group size. 

1. step 1 (warmup):

First, do forward preprocess with tp8, then do forward main (transformer) with tensor parallelism with all backward device , and we store these data, note that the output tensor of forward main we retained acts as the graph for tp6 transformer. Finally do forward postprocess with tp8.

2. step 2 (first chunk)

First, do backward postprocess, then do next batch forward preprocess.

Second, do forward main with new preprocess output on forward device, do backward main on backward device.

I use `first chunk` to describe this step because we do not need to transfer the data of forward device to backward device yet since its correspondding activation is calculated locally. 

Third, do backward preprocess, do forward postprocess.

3. step 3

Repeat step2 (global batch size / micro batch size - 1) times.

From now on, before each recomputation in the `checkpoint_backward` function on the backward device, fetch tensors from the remote (forward device), including checkpoint entry hidden states, RNG states, and all-reduce output.

More details:
1. for backward main, its parameter, `output_tensor`, which will be used at `torch.autograd.backward`, is what we note at step 1; 


2. after each preprocessing, all GPUs will get the result of preprocess named `preprocess_output` which also serves the input of transformer, in backward device, we will store the latest `preprocess_output` for next backward main as parameter `input_tensor` so we can access the gradient of forward main input, but we will not update `output_tensor`.

3. after each forward main on forward device, we will do all-reduce to broadcast the output tensor.

# Model Optimizer and Synchronization

Since backward step only occurs on backward device, so only weight on backward device which are initialized in the same way as tensor model parallelism will get the gradient and be update by `optimizer.step`, then, before computation start on forward device, the latest model weight will be transmitted to forward device. Note that in this step, only the weight within tensor-model-parallelism-region will be transmitted while the weight from non-tensor-parallelism-region like layernorm weight will be synchronized at the end of each iteration using simple send-recv operation.


Timeline:
![Timeline](./doc/timeline.png)

# Idea

When using recompute granularity "full" and recompute method "uniform", the forward pass of the transformer will be replaced by checkpoint forward. There is no gradient calculation during the forward pass within one checkpoint forward. During the checkpoint backward, first, the forward pass is recomputed with gradient calculation enabled, followed by the backward pass. 

(Note: checkpoint forward is not a single operation, it contains several(num_layer/recompute_num_layer) `checkpoint_forward`)
```txt
cf-cf-cf-cf-cb-cb-cb-cb
equal to
cf-cf-cf-cf-recomp-b-recomp-b-recomp-b-recomp-b
```

Therefore, we do not need to concern ourselves with how the forward pass is performed on the forward device. We use chunks to calculate the inner results needed for the backward pass, then transfer these `activations` to the backward device. And as mentioned earlier, on the backward device, the model will be initialized similarly to the tensor parallelism setup (referred to as tp6).

To avoid performing non-overlapped all-reduce communications during recomputation on the backward device, we use a mimic-all-reduce approach within the RowChunkedLinear module as mentioned in the [Initialize Model Section](#initialize-model) which will send the result of the mimic-all-reduce operation to the backward device. Consequently, for each layer and with a split factor of 4 (split4), the system will need to send 8 tensors:

- 5 RNG states (including 1 CPU RNG state, 1 GPU RNG state, and 3 model-parallel region RNG states),

- 1 checkpoint forward hidden state,

- 2 all-reduce results.

# Split 8 design

In the split8 configuration, rank0 and rank1 are designated as forward devices, while rank2-7 are used for backward computation. To ensure that no non-overlapped communication occurs during the forward process, rank0 and rank1 each independently process a single micro-batch during the forward pass. To balance the execution time of each layer's forward pass with the execution time of recompute + backward computation, the backward devices use twice the micro-batch size. Additionally, global computations (e.g., preprocessing and postprocessing) across all tensor parallelism ranks (tp8) also adopt a doubled micro-batch size. Consequently:

The output of preprocessing is first split along the batch dimension into two halves, with rank0 and rank1 each using one half as input.

The results of the forward main process are concatenated along the batch dimension before being used as input for postprocessing.

As previously mentioned, in the split4 configuration, after the forward main process completes, an all-reduce operation broadcasts the data from rank0 to rank1–rank3. In this case, rank1–rank3 use zero tensors. Similarly, in the split8 configuration, the results are scaled up by a factor of two: they are concatenated with a matrix of zeros of the same size. Specifically:

`rank0 = [rank0, 0], rank1 = [0, rank1]`

This allows the same all-reduce operation as in split4 to be used to obtain the input for postprocessing.

Similarly, in the transmission of activations, such concatenation operations are also required. This applies to the 3 tensors among the 8 transmitted tensors that have the shape (s, b, h). While the forward devices use tensors of shape (s, b, h) for transformer computations, the backward devices require tensors of shape (s, 2b, h) for recompute and backward computation. Therefore, based on the original data transmission flow, the backward devices need to receive twice the amount of data. The data from rank0 and rank1 is concatenated along the batch dimension to form the required input for the backward devices.

For computational consistency, before each dropout operation on the forward device, the input with shape (s, b, h) will be expanded to (s, 2b, h) and then split along dimension 1 after the dropout. 

If `concat([dropout(a), dropout(b)], dim=1)` is equal to `dropout(concat([a, b], dim=1))` (actually not), we can omit the expand and split operations mentioned above. Additional, we need to compensate for the RNG state before each dropout operation on forward device because the RNG state changes depend on the input size. See the demo in `tests/random_.py.`