import torch, traceback
print('torch', torch.__version__)
print('mps available', torch.backends.mps.is_available())
for dtype in [torch.bfloat16, torch.float16, torch.float32]:
    print('\n---', dtype, '---')
    try:
        x=torch.randn(4,16,32,device='mps')
        lin=torch.nn.Linear(32,32).to('mps')
        with torch.autocast(device_type='mps', dtype=dtype, enabled=dtype is not torch.float32):
            y=lin(x)
            q=torch.randn(2,2,8,16,device='mps')
            z=torch.nn.functional.scaled_dot_product_attention(q,q,q,is_causal=True)
        print('linear output dtype', y.dtype, 'sdpa output dtype', z.dtype)
        loss=(y.float().square().mean()+z.float().square().mean())
        loss.backward()
        torch.mps.synchronize()
        print('backward ok, x dtype', x.dtype)
    except Exception as e:
        print(type(e).__name__, str(e))
        traceback.print_exc(limit=1)
