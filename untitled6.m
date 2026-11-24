% 基于小生境吸引力的多模态粒子群优化算法
clc; clear; close all;

% 测试函数（多峰函数）
% fun = @(x) sum(sin(x).^2 .* exp(-0.1*x.^2), 2); % 自定义多峰函数
fun = @(x) sum(abs(x).*sin(abs(x)), 2) + 0.1*sum(x.^2, 2);

npeaks = 5; % 预期的峰值数量

% 参数设置
n = 50;        % 粒子数量
dim = 2;       % 变量维度
max_iter = 100; % 最大迭代次数
w = 0.7;       % 惯性权重
c1 = 1.5;      % 个体学习因子
c2 = 1.5;      % 社会学习因子
b = 0.5;       % 吸引力平衡参数
niche_size = 0.2; % 小生境半径比例

% 搜索空间设置
lb = -5*ones(1,dim); % 下限
ub = 5*ones(1,dim);  % 上限
range = ub - lb;

% 初始化粒子
pos = rand(n,dim) .* range + lb;
vel = zeros(n,dim);
pbest_pos = pos;
pbest_val = fun(pos);
[gbest_val, gbest_idx] = max(pbest_val);
gbest_pos = pbest_pos(gbest_idx,:);

% 适应度归一化函数
normalize_fitness = @(f) (f - min(f)) / (max(f) - min(f) + 1e-10);

% 距离归一化函数
normalize_distance = @(d, maxd) 1 - (d / (maxd + 1e-10));

% 可视化设置
if dim == 2
    [X,Y] = meshgrid(linspace(lb(1),ub(1),100), linspace(lb(2),ub(2),100));
    Z = fun([X(:), Y(:)]);
    Z = reshape(Z, size(X));
    figure(1); contourf(X,Y,Z,20); colorbar; hold on;
    h_swarm = scatter(pos(:,1), pos(:,2), 'w', 'filled');
    title('粒子群优化过程');
    xlabel('x1'); ylabel('x2');
end

% 主循环
for iter = 1:max_iter
    % 计算当前适应度
    fit = fun(pos);
    
    % 更新个体最优
    better_idx = fit > pbest_val;
    pbest_pos(better_idx,:) = pos(better_idx,:);
    pbest_val(better_idx) = fit(better_idx);
    
    % 计算所有粒子间的距离
    dist_matrix = pdist2(pos, pos);
    max_dist = max(dist_matrix(:));
    
    % 计算适应度归一化值
    norm_fit = normalize_fitness(pbest_val);
    
    % 为每个粒子选择吸引力最大的几个邻居
    niche_members = cell(n,1);
    for i = 1:n
        % 计算粒子i对所有其他粒子的吸引力
        attraction = zeros(n,1);
        for j = 1:n
            if i == j, continue; end
            norm_dist = normalize_distance(dist_matrix(i,j), max_dist);
            % attraction(j) = ( (1-b)*norm_dist + b*norm_fit(j) );
            attraction(j) = norm_dist *norm_fit(j) ;
        end
        
        % 选择吸引力最大的npeaks-1个粒子作为小生境成员
        [~, sorted_idx] = sort(attraction, 'descend');
        niche_members{i} = sorted_idx(1:min(npeaks-1, n-1));
    end
    
    % 更新速度和位置
    for i = 1:n
        % 从小生境成员中随机选择一个作为社会学习榜样
        niche = niche_members{i};
        if isempty(niche)
            social_best = gbest_pos;
        else
            model_idx = niche(randi(length(niche)));
            social_best = pbest_pos(model_idx,:);
        end
        
        % 更新速度
        vel(i,:) = w*vel(i,:) + ...
                   c1*rand(1,dim).*(pbest_pos(i,:) - pos(i,:)) + ...
                   c2*rand(1,dim).*(social_best - pos(i,:));
        
        % 限制速度
        vel(i,:) = min(max(vel(i,:), -0.2*range), 0.2*range);
        
        % 更新位置
        pos(i,:) = pos(i,:) + vel(i,:);
        
        % 边界处理
        pos(i,:) = min(max(pos(i,:), lb), ub);
    end
    
    % 更新全局最优(仅用于记录)
    [current_best, idx] = max(fit);
    if current_best > gbest_val
        gbest_val = current_best;
        gbest_pos = pos(idx,:);
    end
    
    % 可视化
    if dim == 2
        set(h_swarm, 'XData', pos(:,1), 'YData', pos(:,2));
        drawnow;
    end
    
    % 显示迭代信息
    fprintf('迭代 %d, 最优值: %.4f\n', iter, gbest_val);
end

% 最终结果可视化
if dim == 2
    figure;
    contourf(X,Y,Z,20); colorbar; hold on;
    scatter(pos(:,1), pos(:,2), 'w', 'filled');
    title('最终粒子分布');
    xlabel('x1'); ylabel('x2');
    
    % 显示找到的峰值点
    [~, unique_idx] = unique(round(pos*100)/100, 'rows', 'stable');
    peak_candidates = pos(unique_idx,:);
    peak_values = fun(peak_candidates);
    [~, top_idx] = sort(peak_values, 'descend');
    top_peaks = peak_candidates(top_idx(1:min(npeaks,end)),:);
    scatter(top_peaks(:,1), top_peaks(:,2), 100, 'rx', 'LineWidth',2);
    legend('适应度地形', '粒子', '找到的极值点');
end

fprintf('\n找到的峰值点坐标:\n');
disp(top_peaks);
fprintf('对应的适应度值:\n');
disp(fun(top_peaks));
