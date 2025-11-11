def solve(n, a):
    total_sum = sum(a)
    if total_sum % 2 == 1:
        return a
    target = total_sum // 2
    prefix_sum = 0
    seen = set()
    for i in range(2 * n):
        prefix_sum += a[i]
        if prefix_sum - target in seen:
            return a[i+1:] + a[:i+1]
        seen.add(prefix_sum)
    return -1

n = int(input())
a = list(map(int, input().split()))
result = solve(n, a)
if result == -1:
    print(-1)
else:
    print(' '.join(map(str, result)))
