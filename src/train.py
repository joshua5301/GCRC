import torch
import torch.nn.functional as F
from torch_geometric import seed_everything

from src.models import GCN, evaluate


def fit(model, loss, lr, wd, epochs, eval_every):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    for epoch in range(1, epochs + 1):
        if epoch == epochs // 2:
            optimizer = torch.optim.Adam(model.parameters(), lr=lr * 0.1, weight_decay=wd)
        model.train()
        optimizer.zero_grad()
        loss().backward()
        optimizer.step()
        if epoch % eval_every == 0 or epoch == epochs:
            yield


def train_teacher(args, graph, val, test):
    seed_everything(args.teacher_seed)
    model = GCN(graph.num_features, args.hidden, int(graph.y.max()) + 1, args.teacher_dropout, args.teacher_layers).to(graph.x.device)
    mask = graph.train_mask
    best, state = -1.0, None
    for _ in fit(model, lambda: F.nll_loss(model(graph.x, graph.adj)[mask], graph.y[mask]), args.lr, args.teacher_wd, args.epochs, args.eval_every):
        acc = evaluate(model, *val)[0]
        if acc > best:
            best, state = acc, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        logits = model(graph.x, graph.adj).double()
    val_acc, val_ce = evaluate(model, *val)
    return dict(logits=logits, val_acc=val_acc, val_ce=val_ce, test_acc=evaluate(model, *test)[0])


def train_student(args, x, y, val, test, seed):
    seed_everything(seed)
    model = GCN(x.shape[1], args.hidden, y.shape[1], args.dropout).to(x.device)
    best = -1.0, 0.0, 0.0
    for _ in fit(model, lambda: -(y * model(x)).sum(1).mean(), args.lr, args.weight_decay, args.epochs, args.eval_every):
        val_acc, val_ce = evaluate(model, *val)
        if val_acc > best[0]:
            best = val_acc, evaluate(model, *test)[0], val_ce
    return best
