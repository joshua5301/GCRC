from pathlib import Path

import numpy as np
import torch

from src.bilevel import bilevel
from src.clustering import cell_means, cluster
from src.data import BUDGET, load_dataset, propagate
from src.hyperparams import get_args
from src.ops import make_deterministic
from src.train import train_student, train_teacher

args = get_args()
make_deterministic()
device = torch.device('cpu' if args.gpu < 0 else f'cuda:{args.gpu}')
print(vars(args))

graph, val, test = load_dataset(args.dataset, args.data_dir, device)
cells = BUDGET[(args.dataset, args.ratio)]
h = propagate(graph).double()
if args.train_teacher:
    teacher = train_teacher(args, graph, val, test)
    print(f"teacher: val {teacher['val_acc']:.2f}  test {teacher['test_acc']:.2f}")
    logits = teacher['logits']
else:
    name = f'L{args.teacher_layers}_h{args.hidden}_wd{args.teacher_wd:g}_d{args.teacher_dropout:g}_s{args.teacher_seed}'
    logits = torch.load(Path(args.teacher_dir) / args.dataset / f'{name}.pt').to(device)
q = (logits / args.T).softmax(1)
assign = cluster(h, q, logits.argmax(1), cells, args.lam)
if args.penalty is None:
    x, y = cell_means(h, assign, cells), cell_means(q, assign, cells)
else:
    x, y = bilevel(h, q, assign, cells, args.penalty, args.steps, args.rank, args.stage2_lr, args.leak)

out = Path(args.save_dir) / args.dataset
out.mkdir(parents=True, exist_ok=True)
torch.save(dict(x=x.float().cpu(), y=y.float().cpu(), adj=torch.eye(cells), teacher_q=q.float().cpu(), assign=assign.cpu()), out / f'{args.ratio:g}.pt')

scores = np.array([train_student(args, x.float(), y.float(), val, test, args.seed + i) for i in range(args.repeat)])
print(f'{args.dataset} {args.ratio:g}: test {scores[:, 1].mean():.2f} +- {scores[:, 1].std():.2f}  val {scores[:, 0].mean():.2f}')
