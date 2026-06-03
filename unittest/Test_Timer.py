import time
from contextlib import contextmanager

@contextmanager
def timer():
    start = time.time()
    yield
    end = time.time()
    print(f"Elapsed time: {end - start:.2f} seconds")
    
with timer(): 
    ans = 1
    for i in range(1000000):
        ans += (1 * ans) % (1e9+7)