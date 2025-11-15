# Megatron-Core Process Group Patch Verification

## Issue
PyTorch profiler was capturing `"undefined"` for Parallel all-reduce operations because Megatron-Core doesn't set `group_desc` parameter when creating the X_PARALLEL_GROUP.

## Fix
Updated `megatron-venv/patch_megatron_group_desc.py` to add `X_PARALLEL_GROUP` to the multiline patches (line 19-21).

## Docker Image
- **Image**: `registry.gitlab.com/ori9000/my-astra-sim/megatron-trace:v3`
- **Status**: Patch applied and verified

## Docker Creation

### Build, tag, and push

```bash
# Build the image
docker build -t megatron-trace:latest -f Dockerfile.megatron-trace .

# Tag for Technion registry
docker tag megatron-trace:latest dpl-reg01.ece.technion.ac.il/ori.cohen/megatron-trace:v1

# Push to registry
docker push dpl-reg01.ece.technion.ac.il/ori.cohen/megatron-trace:v1
```

### Step 2: Import to Enroot on DGX

```bash
# SSH to DGX
ssh ori.cohen@132.68.48.156

# Create images directory
mkdir -p ~/images

# Import from registry to Enroot
enclient -i registry.gitlab.com/ori9000/my-astra-sim/megatron-trace:v3 -o ~/images/megatron-trace-v3.sqsh
```


## Interactive Verification Commands

```bash
# Run container with patch mounted
docker run --rm -it -v $(pwd)/megatron-venv:/patch registry.gitlab.com/ori9000/my-astra-sim/megatron-trace:v3 bash

# Apply patch
python3 /patch/patch_megatron_group_desc.py

# Verify DATA_PARALLEL_GROUP is patched (line ~498)
sed -n '493,502p' /usr/local/lib/python3.10/dist-packages/megatron/core/parallel_state.py

# Check all group_desc occurrences (should show 5 lines)
grep -n "group_desc=" /usr/local/lib/python3.10/dist-packages/megatron/core/parallel_state.py

# Verify Python imports without errors
python3 -c 'import megatron.core.parallel_state' && echo "✓ Import successful"

exit
```

## Expected Output
The patch should add these `group_desc` values:
- Line ~498: `DATA_PARALLEL_GROUP` ← **Fixed**
- Line ~500: `DATA_PARALLEL_GROUP_GLOO`
- Line ~544: `CONTEXT_PARALLEL_GROUP`
- Line ~581: `TENSOR_MODEL_PARALLEL_GROUP`
- Line ~603: `PIPELINE_MODEL_PARALLEL_GROUP`

## Result
New traces will have `"Process Group Description": "DATA_PARALLEL_GROUP"` instead of `"undefined"` for DP all-reduce operations.






