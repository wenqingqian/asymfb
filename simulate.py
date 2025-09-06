for i in range(2):
    start_rank = i * 4
    end_rank = (i + 1) * 4
    for j in range(4):
        ranks = range(start_rank + j, end_rank, 4)
        print(list(ranks))