def solve(nums: list[int]):
    n = len(nums)
    if n==0: return

    now = nums[0]
    new_list = []
    new_list.append(now)

    i=0
    while(i<n): # 后续没有元素
        if nums[i]!= now:
            new_list.append(nums[i])
            now = nums[i]
        i+=1


    return len(new_list), new_list

def solve_(nums: list[int]):
    n = len(nums)
    if n == 0: return
    now = nums[0]

    i=1
    count = 1
    while i+count<n:
        if now != nums[i+count]:
            nums[i] = now
            now = nums[i+count]
        else:
            count += 1
        i+=1

    length = n-count
    return length, nums[:length]

nums = [1,1,2]
nums = [0,0,1,1,1,2,2,3,3,4]
# print(solve_(nums))
print(solve(nums))