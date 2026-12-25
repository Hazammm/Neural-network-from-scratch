# Break the Network

A neural network written from scratch in NumPy, training live in your browser. Change one setting and it stops learning. The page shows which layer lost the signal, and why.

![The network learns two spirals. Sigmoid neurons make its gradient vanish, huge starting weights make it explode, and the fix brings it back.](images/demo.gif)

## Five ways to break it

Left alone, eight layers of eight ReLU neurons learn to tell two spirals apart in 1,000 steps. They get 99.5% right on points they have never seen. Each button changes one setting:

| Change | Result | Why |
| --- | --- | --- |
| Sigmoid neurons | The gradient vanishes | It leaves the output at 0.03 and reaches layer 1 at 0.00000007, about 430,000 times smaller. |
| Starting weights ×3 | The gradient explodes | The loss passes 44 billion by step 5, and the correction that follows wrecks the network. |
| All-zero weights | Nothing moves | Every neuron gives the same answer, so the gradient is exactly 0. |
| Learning rate 2 | The neurons die | Big steps push ReLU neurons onto their flat side. By step 22 a whole layer outputs zero, and it can never recover. |
| Learning rate 0.001 | Too slow | The steps are too small to get there in time. |

## Run it

The page has to come from a web server, because browsers will not load modules straight from disk.

```
git clone https://github.com/Hazammm/break-the-network
cd break-the-network
python -m http.server
```

Then open http://localhost:8000. The first visit downloads about 9 MB of Python.

To run the tests:

```
pip install numpy pytest
pytest
```

Two sets of tests are skipped unless you install what they need: `pip install torch` for the PyTorch comparison, and `pip install playwright` then `playwright install chromium` for the page.

To train the whole map again, which takes under an hour on a 2-core laptop:

```
python experiments.py
```

## Licence

[MIT](LICENSE)
