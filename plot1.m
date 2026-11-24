function [solutions, fitness, stats] = plot1(func, lb, ub, options)
    dim = length(lb);
    pop_size = options.pop_size;
    max_iter = options.max_iter;
    radius = options.species_radius;
    a=0.1;
    l=0;
    % 初始化
    pop = repmat(lb, pop_size, 1) + rand(pop_size, dim).*(ub-lb);
    vel = zeros(pop_size, dim);
    fitness = func(pop);
    pbest = pop;
    pbest_fit = fitness;
    pbest_fit=pbest_fit';
    
    % 主循环
    for iter = 1:max_iter
        % 改为随迭代线性变化的权重
% a = 0.9 - 0.5*(iter/max_iter);  % 迭代早期更重距离，后期更重适应度
% a= 0.5 + 0.4*cos(pi*iter/max_iter);  % 余弦变化50%-90%
options.w = 0.9 - 0.5*(iter/max_iter)^2;  % 线性递减

        % 物种形成
        seeds = [];
        seeds_idx=[];
        remaining_pop = 1:pop_size;
        remaining_fit = pbest_fit;


        dists=pdist2(pbest,pbest);
        norm_fit=(pbest_fit-min(pbest_fit))/(max(pbest_fit)-min(pbest_fit));
        
        for i=1:pop_size
            norm_dist=(dists(i,:)-min(dists(i,:)))/(max(dists(i,:))-min(dists(i,:)));
             % attract(i,:)=a*norm_dist+(1-a)*norm_fit;
            % attract(i,:)=norm_dist.*((1-a)*norm_fit);
            attract(i,:)=dists(i,:).*pbest_fit;
            % 几何平均或指数组合
% attract(i,:) = (norm_dist.^a) .* (norm_fit.^(1-a));

        end


        while ~isempty(remaining_pop)
            [best_fit, best_idx] = min(remaining_fit);
            seed = remaining_pop(best_idx);
            seeds_idx=[seeds_idx,seed];

            % 移除该物种成员
            % for i=1:length(remaining_pop)
                remain_attraction=attract(remaining_pop,seed);
            % end
            k = adaptive_niche_size(remain_attraction,iter,max_iter);
            % k=elbow_method(remain_dists);
            % k = niche_size_method(remain_attraction);
            k=round(k);
            % members = remain_dists < radius;
            if ~isempty(k)
                [~,members] = mink(remain_attraction,k);
                remaining_pop(members) = [];
                remaining_fit(members) = [];
            else
                remaining_pop = [];
                remaining_fit = [];
            end

        end
        % [~, seeds, seeds_fit] = getSubswarmGuides(pbest, pbest_fit);


        
        % 更新每个粒子
        for i = 1:pop_size
            % 找到最近的物种中心
            if ~isempty(seeds_idx)
                if iter>=l*max_iter
                attraction=attract(i,seeds_idx);
                [~, nearest_seed] = min(attraction);
                guide = pbest(seeds_idx(nearest_seed),:);
                else
                    [~,id]=min(attract(:,i));
                    guide = pbest(id,:);
                end
            else
                guide = pbest(i,:);
            end
            
            % PSO更新
            r1 = rand(1,dim); r2 = rand(1,dim);
            vel(i,:) = options.w*vel(i,:) + options.c1*r1.*(pbest(i,:)-pop(i,:)) + options.c2*r2.*(guide-pop(i,:));
            pop(i,:) = pop(i,:) + vel(i,:);
            pop(i,:) = min(max(pop(i,:), lb), ub);
            
            % 评估
            current_fit = func(pop(i,:));
            if current_fit < pbest_fit(i)
                pbest(i,:) = pop(i,:);
                pbest_fit(i) = current_fit;
            end
        end



        % 定期重新初始化密集区域
        % if mod(iter,10) == 0 && iter<=0.5*max_iter
        %     [~, idx] = sort(pbest_fit);
        %     to_reset = idx(floor(end*0.9):end);
        %     pbest(to_reset,:) = repmat(lb,length(to_reset),1) + rand(length(to_reset),dim).*(ub-lb);
        %     pbest_fit(to_reset) = func(pbest(to_reset,:));
        % end
    end
    
    % 最终物种提取
    solutions = get_species_seeds(pbest, pbest_fit, radius);
    fitness = func(solutions);
    
    % 返回结果
    [solutions, fitness] = filter_solutions(solutions, fitness, options);
    stats = compute_stats(fitness);
end

% 解过滤函数
function [unique_sols, unique_fits] = filter_solutions(solutions, fitness, options)
    if isempty(solutions)
        unique_sols = [];
        unique_fits = [];
        return;
    end
    
    [sorted_fit, idx] = sort(fitness);
    sorted_sols = solutions(idx,:);
    
    unique_sols = sorted_sols(1,:);
    unique_fits = sorted_fit(1);
    
    for i = 2:size(sorted_sols,1)
        dists = pdist2(sorted_sols(i,:), unique_sols);
        if all(dists > options.min_distance)
            unique_sols = [unique_sols; sorted_sols(i,:)];
            unique_fits = [unique_fits; sorted_fit(i)];
        end
    end
end

% 物种中心提取
function seeds = get_species_seeds(pop, fitness, radius)
    seeds = [];
    remaining_pop = pop;
    remaining_fit = fitness;
    
    while ~isempty(remaining_pop)
        [~, best_idx] = min(remaining_fit);
        seed = remaining_pop(best_idx,:);
        seeds = [seeds; seed];
        
        dists = pdist2(seed, remaining_pop);
        remaining_pop(dists < radius,:) = [];
        remaining_fit(dists < radius) = [];
    end
end

% 统计计算
function stats = compute_stats(fitness)
    stats = struct();
    if ~isempty(fitness)
        stats.best_fitness = min(fitness);
        stats.worst_fitness = max(fitness);
        stats.mean_fitness = mean(fitness);
        stats.rms_fitness = sqrt(mean(fitness.^2));
        stats.num_solutions = length(fitness);
        
        stats.output_table = array2table([stats.best_fitness, stats.worst_fitness,...
                                        stats.mean_fitness, stats.rms_fitness,...
                                        stats.num_solutions], ...
                                       'VariableNames', {'Best', 'Worst', 'Mean', 'RMS', 'Count'});
    else
        stats.output_table = array2table(NaN(1,5), 'VariableNames', {'Best', 'Worst', 'Mean', 'RMS', 'Count'});
    end
end
% 修改为基于密度的方法（示例）
% 修改为基于密度的方法（示例）
function k = niche_size_method(distances)
    % 计算局部密度（如使用高斯核密度）
    sigma = median(distances); % 带宽
    densities = exp(-(distances.^2)/(2*sigma^2));
    
    % 找密度突降点
    sorted_densities = sort(densities, 'descend');
    diff_dens = diff(sorted_densities);
    [~, k] = max(abs(diff_dens)); 
    k = max(1, min(k, length(distances)/3)); % 限制范围
end




function k = elbow_method(distances)
    % 确保距离为正且无零值
    distances = max(distances, eps);  
    
    % 核心修正：将距离转换为随距离增大而单调递增的指标
    % 方案1: 直接用距离作为需最小化的指标（倒置肘部法则逻辑）
    [sorted_dist, idx] = sort(distances, 'ascend');  % 距离越小越优先
    cumulative = cumsum(sorted_dist) / sum(sorted_dist);
    
    % 找曲率最大点（拐点）
    diff2 = diff(cumulative, 2);
    [~, k] = max(diff2);  % 注意改为max
    
    % 约束k的范围（建议不超过粒子数的1/3）
    k = min(max(k+1, 3), ceil(length(distances)/3)); 
end
function k = adaptive_niche_size(attraction, t, maxGen)
    % 随迭代次数动态调整基础大小
    base_size = max(2, round(length(attraction)*(0.3 - 0.2*t/maxGen))); 
    
    % 基于吸引力的标准差调整
    sigma = std(attraction);
    adj_factor = 1 + tanh(2*(sigma-0.5));  % 自适应调整因子
    
    k = round(base_size * adj_factor);
    k = min(max(k, 3), length(attraction)/2);  % 合理边界
end

