//////////////////////////////////////////////////
+ [AsymFB](#asymfb)
  + [Usage](#usage)
+ [Initial](#initial)
  + [Initialize Parallel Group](#initialize-parallel-group)
  + [Initialize Model](#initialize-model)
+ [Train](#train)
+ [Idea](#idea)
# AsymFB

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
- Mirror group

## Initialize Model

- If rank is in the forward group ranks list initialize the model with chunked attention and chunked MLP. The term `chunked` refers to simulating tensor parallelism on a single GPU by setting the chunk size equal to the tensor parallel size. All weights and operations will be copied chunk size times. Note, for ColumnParallelLinear it is replicated chunk size times. However, for RowParallelLinear, instead of replicating it, a new function called RowChunkedLinear is created. The reason is that we do not need a true reduce operation as in RowParallelLinear but simply sum up the results from the chunked computations of ColumnParallelLinear.
  
- If rank is in the backward group ranks list, initialize the model with the Megatron default configuration, which involves parallel attention and parallel MLP, with the world size equal to the tensor parallel size.
  
- If using selective split parallel (set as default), initialize the vocabulary embedding layer with the world size equal to the split group size (8).

Note: In AsymFB, the tensor parallel size equals the size of the backward group.

# Train

With selective split parallel, the preprocess and postprocess steps will be executed on all GPUs, meaning tensor parallelism with the world size equal to the split group size. 

1. step 1 (warmup):

First, do forward preprocess with tp8, then do forward main (transformer) with tensor parallelism with all backward device (the model initialization metioned before), and we store these data, note that the output tensor of forward main we retained acts as the graph for tp6 transformer. Finally do forward postprocess with tp8.

2. step 2 (first chunk)

First, do backward postprocess, then do next batch forward preprocess.

Second, do forward main with new preprocess output at forward device, do backward main at backward device.

I use `first chunk` to describe this step because we do not need the data of forward device yet since its correspondding activation is calculated locally.

Third, do backward preprocess, do forward postprocess.

More details, 1. for backward main, its parameter, `output_tensor`, which will be used at `torch.autograd.backward`, is what we note at step 1; 2. after each preprocessing, all GPUs will get the result of preprocess named `preprocess_output` which also serves the input of transformer, in backward device, we will store the latest `preprocess_output` for next backward main as parameter `input_tensor` so we can access the gradient of forward main input, but we will not update `output_tensor`.

Timeline:****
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


