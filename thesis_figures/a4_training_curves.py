"""
Appendix A4: training and validation loss

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.a4_training_curves [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/a4_training_curves.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def _loss_from_log(D):
    if not D.args.train_log or not os.path.exists(D.args.train_log):
        raise Missing('the loss of every epoch: retrain the main model with the current train_unet.py '
                      '(python train_unet.py --retrain), or pass --train-log with its printed output')
    rx = re.compile(r'Epoch (\d+)/\d+, Train loss: ([-0-9.eE+]+), Val loss: ([-0-9.eE+]+)')
    ep, trl, val = [], [], []
    for line in open(D.args.train_log):
        m = rx.search(line)
        if m:
            ep.append(int(m.group(1))); trl.append(float(m.group(2))); val.append(float(m.group(3)))
    if not ep:
        raise Missing(f'epoch lines in {D.args.train_log}')
    if len(set(ep)) < len(ep):        # several trainings in one log: keep the last
        start = max(i for i, e in enumerate(ep) if e == 1)
        ep, trl, val = ep[start:], trl[start:], val[start:]
    return ep, trl, val


def _plot_training(D, ep, trl, val):
    best = ep[int(np.argmin(val))]
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    ax.plot(ep, trl, color='0.3', lw=1.2, label='training')
    ax.plot(ep, val, color=COL['U-Net'], lw=1.2, label='validation')
    ax.axvline(best, color='0.5', ls=':', lw=0.8)
    ax.text(best, max(max(trl), max(val)), f' best epoch {best}', fontsize=6.5, va='top')
    ax.set_xlabel('epoch'); ax.set_ylabel('Poisson loss'); ax.legend()
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    save(fig, 'A4_training_curves', f"Training and validation loss per epoch; the model of the best validation epoch "
                                    f"({best}) is kept (early stopping).")


def A4_training(D):
    D.pred()
    hist = D.A.get('training', {}).get('history') if isinstance(D.A.get('training'), dict) else None
    if hist:
        ep, trl, val = (list(x) for x in zip(*hist))
    else:
        ep, trl, val = _loss_from_log(D)
    _plot_training(D, ep, trl, val)

ITEM, make = 'A4', A4_training

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
