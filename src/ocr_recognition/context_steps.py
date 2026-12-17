"""Speculate only between host synchronizations. Fall back from the initial prefix."""
import math


class RetryBucket(Exception):
    pass


def window_greedy(decoder, decode, memory, max_length, sos_token, eos_token, window):
    import torch

    batch = memory.size(1)
    prefix = torch.empty((max_length + 2, batch), dtype=torch.long, device=memory.device)
    prefix[0].fill_(sos_token)
    sentences, probabilities = [[sos_token] * batch], [[1] * batch]
    ended = [sos_token == eos_token] * batch
    state = memory
    count = 0
    for start in range(0, max_length + 1, window):
        if all(ended):
            break
        pending = []
        for step in range(start, min(start + window, max_length + 1)):
            output, state = decode(prefix[:step + 1], state)
            if not output.is_cuda or output.dtype != torch.float32 or not 5 <= output.shape[-1] <= 2 ** 24:
                raise RetryBucket
            values, indices = torch.topk(torch.softmax(output, dim=-1)[:, -1, :], 2)
            prefix[step + 1].copy_(indices[:, 0])
            pending.append(torch.cat((values, indices[:, :1].to(values.dtype)), dim=1))
            del output
        for rows in torch.stack(pending).cpu().tolist():
            if all(ended):
                break
            if any(not math.isfinite(a) or not math.isfinite(b) or a == b for a, b, _ in rows):
                raise RetryBucket
            tokens = [int(row[2]) for row in rows]
            sentences.append(tokens)
            probabilities.append([row[0] for row in rows])
            ended = [done or token == eos_token for done, token in zip(ended, tokens, strict=True)]
            count += 1
    decoder.token_steps += count
    return sentences, probabilities
