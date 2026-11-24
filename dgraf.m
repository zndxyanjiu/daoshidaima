% 计算图的可达矩阵
function P=dgraf(A)
n = size(A,1);
P = A;
% 计算矩阵$B_n$
for i = 2:n
    P = P+A^i;
end
P(P ~= 0) = 1; % 将不为0的元素变为1
P;