# Neural Network From Scratch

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

## Where training survives

Each network was trained with 224 mixes of learning rate and starting weights, five times each. That is 10,080 runs. A mix works if it averages at least 95% right on unseen points.

| Mixes that work | 2 layers | 4 layers | 8 layers |
| --- | --- | --- | --- |
| ReLU | 21.9% | 8.5% | 0.4% |
| tanh | 22.8% | 17.0% | 8.9% |
| sigmoid | 11.6% | 6.7% | 0% |

![Nine maps of learning rate against starting weights. The bright area that works shrinks as layers are added.](images/map.png)

- **Depth shrinks the safe zone.** With eight ReLU layers, one mix in 224 works: the one the page opens with.
- **tanh copes with depth best here.** At eight layers it has 20 working mixes, ReLU has 1 and sigmoid has none.
- **Deeper networks need smaller steps.** The highest learning rate that works for ReLU falls from 2 to 1 to 0.05.
- **Sigmoid never works with the textbook starting weights.** Its slope is at most 1/4, so the weights have to make up for it: at least ×1.5 with two layers, and ×3 with four.

## How it works

- [`network.py`](network.py) is the whole network: forward pass, backpropagation and gradient descent, using only NumPy.
- [`lab.py`](lab.py) runs one training session and names what went wrong from its gradients.
- [`experiments.py`](experiments.py) trains every mix on the map and saves [`results.json`](results.json).
- [`app.js`](app.js) only draws and handles the controls. The page runs the same `network.py` through [Pyodide](https://pyodide.org), which is Python compiled for the browser.

Backpropagation is one loop. It hands the error back a layer at a time, and this line does it:

```python
delta = delta @ self.W[layer].T * self.slope(self.a[layer])
```

Each layer multiplies the error by its weights and by the slope of its neurons. Eight small numbers multiplied together vanish, and eight big ones explode.

## How it was checked

- **Against the definition of a gradient.** The tests nudge every weight, measure how far the loss moves, and compare that with backpropagation.
- **Against PyTorch.** From the same starting weights, the loss agrees to 12 decimal places at every one of 100 training steps, for all three kinds of neuron.
- **Against a simple baseline.** With no hidden layers the network can only draw a straight line, and it gets 73%. So 75% on this data is not learning the spirals.
- **Against itself.** The tests retrain the page's six examples and compare them with the saved map. They also open the page in a real browser and check that every button gives the same verdict as the Python code.

## What did not work

- **The first "healthy" example.** At a learning rate of 0.1 it failed from 3 of 10 random starts. At 0.05 it works from all 10.
- **Two random starts per mix.** That made several mixes look reliable for eight sigmoid layers. With five starts, none of them were.
- **Obvious advice.** An early version suggested more steps for slow runs and smaller weights for jammed neurons. Checked against every mix, extra steps clearly helped fewer than half of the slow runs, and smaller weights almost never helped the jammed ones. Both are gone.
- **Drawing every answer as it came.** At high learning rates the picture flashed up to 30 times a second, which can trigger seizures. It now fades between answers.

## Limits

- This is a toy problem: 200 points, eight neurons per layer, 1,000 steps and plain gradient descent. Adam, normalisation and skip connections exist to widen the safe zone, and none of them are here.
- The percentages depend on the ranges tried: learning rates from 0.001 to 100, and starting weights from ×0 to ×10.
- The verdicts are rules of thumb. When two things are wrong at once, the page names one of them.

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

This project is licensed under [MIT](LICENSE)
