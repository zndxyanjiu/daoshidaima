function [solutions, fitness_values, stats] = Enhanced_QPSO(fobj, lb, ub, options)
    % 参数初始化
    dim = length(lb);
    pop_size = options.pop_size;
    max_iter = options.max_iter;
    
    % 改进的精英池参数
    elite_size = min(20, floor(pop_size/2)); % 扩大精英池大小
    elite_pool = repmat(lb, elite_size, 1) + rand(elite_size, dim) .* repmat(ub-lb, elite_size, 1);
    elite_fitness = inf(elite_size, 1);
    last_improvement = 0;
    
    % 初始化种群
    pop = repmat(lb, pop_size, 1) + rand(pop_size, dim) .* repmat(ub-lb, pop_size, 1);
    fitness = arrayfun(@(i) fobj(pop(i,:)), 1:pop_size)';
    
    % 初始化历史最优
    pbest = pop;
    pbest_fitness = fitness;
    [gbest_fitness, gidx] = min(fitness);
    gbest = pop(gidx,:);
    
    % 主循环
    for iter = 1:max_iter
        % 动态收缩系数
        beta = 0.6 * (1 - iter/max_iter) + 0.1;
        
        % 改进的动态权重mbest计算
        [mbest, ~] = enhanced_dynamic_mbest(pbest, pbest_fitness, iter, max_iter, pop);
        
        % 更新粒子位置
        for i = 1:pop_size
            phi = rand(1,dim);
            p = phi .* pbest(i,:) + (1-phi) .* gbest;

            u = rand(1,dim);
            if rand() < 0.5
                new_pos = p + beta * abs(mbest - pop(i,:)) .* log(1./(u+eps));
            else
                new_pos = p - beta * abs(mbest - pop(i,:)) .* log(1./(u+eps));
            end

            % 边界处理
            new_pos = max(min(new_pos, ub), lb);
            
            % 评估新位置
            new_fit = fobj(new_pos);
            
            % 更新个体最优
            if new_fit < pbest_fitness(i)
                pop(i,:) = new_pos;
                fitness(i) = new_fit;
                pbest(i,:) = new_pos;
                pbest_fitness(i) = new_fit;
                
                % 更新全局最优
                if new_fit < gbest_fitness
                    gbest = new_pos;
                    gbest_fitness = new_fit;
                end
                
                % 改进的精英池更新
                % [elite_pool, elite_fitness] = enhanced_update_elite_pool(...
                %     elite_pool, elite_fitness, new_pos, new_fit, ub-lb, fobj);
            end
        end


% 保存更新前的精英解信息用于比较
        prev_best = min(elite_fitness);
        
        % 5. 更新精英池（传入lb和ub）
        [elite_pool, elite_fitness] = updateElitePool(pop, fitness, elite_pool, elite_fitness, elite_size, lb, ub);



        
        % 自适应调整精英池大小
        current_best = min(elite_fitness);
        %if current_best < gbest_fitness
          if current_best < prev_best  
            last_improvement = iter;
            elite_size = min(pop_size, elite_size + ceil(pop_size*0.05));
        elseif (iter - last_improvement) > max_iter*0.1
            elite_size = max(5, elite_size - ceil(pop_size*0.03));
            last_improvement = iter;
        end
        
        % 改进的精英池混合优化（更频繁执行）
        if mod(iter, 20) == 0 && iter > 0.5*max_iter
            [elite_pool, elite_fitness] = enhanced_hybrid_optimize(...
                elite_pool, elite_fitness, fobj, lb, ub, iter/max_iter);
        end
        
        % 新增：周期性峰值验证和补充（每100代）
        if mod(iter, 100) == 0
            [elite_pool, elite_fitness] = peak_validation_and_supplement(...
                elite_pool, elite_fitness, fobj, lb, ub, pop_size);
        end
    end
    
    % 最终优化精英池
    [elite_pool, elite_fitness] = final_refinement(elite_pool, elite_fitness, fobj, lb, ub);
    
    % 输出精英池中的解作为多模态解
    [solutions, fitness_values] = remove_duplicate_solutions(elite_pool, elite_fitness, ub-lb);
    
    % 统计信息
    stats = struct();
    if ~isempty(fitness_values)
        stats.best_fitness = min(fitness_values);
        stats.worst_fitness = max(fitness_values);
        stats.mean_fitness = mean(fitness_values);
        stats.rms_fitness = sqrt(mean(fitness_values.^2));
        stats.num_solutions = size(solutions, 1);
        
        stats.output_table = table(...
            stats.best_fitness, stats.worst_fitness,...
            stats.mean_fitness, stats.rms_fitness,...
            stats.num_solutions,...
            'VariableNames', {'Best', 'Worst', 'Mean', 'RMS', 'Count'});
    else
        stats.output_table = table(...
            NaN, NaN, NaN, NaN, 0,...
            'VariableNames', {'Best', 'Worst', 'Mean', 'RMS', 'Count'});
    end
end

%% 改进的动态权重mbest计算
function [mbest, weights] = enhanced_dynamic_mbest(pbest, fitness, iter, max_iter, pop)
    % 计算粒子差异度（基于欧氏距离）
    distances = pdist2(pbest, pbest);
    diversity = sum(distances, 2);
    diversity_weights = diversity / (max(diversity) + eps);
    
    % 计算适应度权重
    normalized_fitness = fitness - min(fitness);
    fitness_weights = 1./(1 + normalized_fitness);
    
    % 计算局部密度权重
    [~, centers] = kmeans(pop, 3); % 简单聚类
    density = 1./(1 + pdist2(pbest, centers));
    density_weights = sum(density, 2);
    density_weights = density_weights / (max(density_weights) + eps);
    
    % 动态调整权重比例
    alpha = 0.3 + 0.5*(iter/max_iter);
    beta = 0.2 + 0.3*(iter/max_iter);
    weights = alpha*fitness_weights + beta*diversity_weights + (1-alpha-beta)*density_weights;
    weights = weights / sum(weights);
    
    mbest = sum(pbest .* weights, 1);
end

%% 改进的精英池更新
function [elite_pool, elite_fitness] = enhanced_update_elite_pool(...
        elite_pool, elite_fitness, new_pos, new_fit, range, fobj)
    
    [worst_fit, worst_idx] = max(elite_fitness);
    if new_fit < worst_fit
        % 计算与精英池的最小距离（归一化到[0,1]）
        norm_dist = pdist2(new_pos./range, elite_pool./range);
        min_dist = min(norm_dist);
        
        % 更灵活的多样性阈值
        diversity_threshold = 0.05 + 0.1 * (1 - new_fit/(worst_fit+eps));
        
        if min_dist > diversity_threshold || all(elite_fitness == inf)
            elite_pool(worst_idx,:) = new_pos;
            elite_fitness(worst_idx) = new_fit;
        else
            % 如果解很接近但质量更好，替换最近的那个
            [~, closest_idx] = min(norm_dist);
            if new_fit < elite_fitness(closest_idx)
                elite_pool(closest_idx,:) = new_pos;
                elite_fitness(closest_idx) = new_fit;
            end
        end
    end
end

%% 改进的精英池混合优化
function [elite_pool, elite_fitness] = enhanced_hybrid_optimize(...
        elite_pool, elite_fitness, fobj, lb, ub, progress)
    
    for i = 1:size(elite_pool,1)
        % 根据解的排名分配不同的优化强度
        [~, rank_idx] = sort(elite_fitness);
        rank = find(rank_idx == i);
        % 确保max_eval是正整数
        max_eval = max(50, min(200, round(50 + 100 * (1 - rank/length(elite_fitness)))));
        
        try
            options = optimoptions('fmincon', 'Display', 'off', ...
                'MaxFunctionEvaluations', max_eval, ...
                'StepTolerance', 1e-10 * (1 + progress));
            opt_x = fmincon(fobj, elite_pool(i,:), [], [], [], [], lb, ub, [], options);
            elite_pool(i,:) = opt_x;
        catch
            options = optimset('Display', 'off', 'MaxFunEvals', max_eval, ...
                'TolX', 1e-8 * (1 + progress));
            opt_x = fminsearch(fobj, elite_pool(i,:), options);
            elite_pool(i,:) = max(min(opt_x, ub), lb);
        end
    end
    elite_fitness = arrayfun(@(i) fobj(elite_pool(i,:)), 1:size(elite_pool,1))';
end


%% 新增：峰值验证和补充
function [elite_pool, elite_fitness] = peak_validation_and_supplement(...
        elite_pool, elite_fitness, fobj, lb, ub, pop_size)
    
    dim = length(lb);
    range = ub - lb;
    
    % 1. 识别可能遗漏的区域
    valid_elite = elite_pool(isfinite(elite_fitness), :);
    if size(valid_elite,1) > 3
        % 使用k-means聚类识别稀疏区域
        [~, centers] = kmeans(valid_elite, min(5, size(valid_elite,1)));
        density = pdist2(centers, valid_elite);
        density = min(density, [], 2);
        [~, sparse_idx] = maxk(density, 2);
        
        % 在这些区域生成新候选解
        for i = 1:length(sparse_idx)
            new_candidates = repmat(centers(sparse_idx(i),:), 5, 1) + ...
                0.1 * range .* randn(5, dim);
            new_candidates = max(min(new_candidates, ub), lb);
            new_fitness = arrayfun(@(i) fobj(new_candidates(i,:)), 1:5)';
            
            % 尝试加入精英池
            for j = 1:5
                [elite_pool, elite_fitness] = enhanced_update_elite_pool(...
                    elite_pool, elite_fitness, new_candidates(j,:), new_fitness(j), range, fobj);
            end
        end
    end
    
    % 2. 全局随机补充
    if rand() < 0.3
        new_pos = lb + rand(1,dim) .* range;
        new_fit = fobj(new_pos);
        [elite_pool, elite_fitness] = enhanced_update_elite_pool(...
            elite_pool, elite_fitness, new_pos, new_fit, range, fobj);
    end
end

%% 新增：最终精炼
function [elite_pool, elite_fitness] = final_refinement(...
        elite_pool, elite_fitness, fobj, lb, ub)
    
    dim = length(lb);
    refined_pool = [];
    refined_fitness = [];
    
    for i = 1:size(elite_pool,1)
        if isfinite(elite_fitness(i))
            try
                options = optimoptions('fmincon', 'Display', 'off', ...
                    'MaxFunctionEvaluations', 200, 'StepTolerance', 1e-12);
                opt_x = fmincon(fobj, elite_pool(i,:), [], [], [], [], lb, ub, [], options);
                refined_pool = [refined_pool; opt_x];
                refined_fitness = [refined_fitness; fobj(opt_x)];
            catch
                options = optimset('Display', 'off', 'MaxFunEvals', 200, 'TolX', 1e-10);
                opt_x = fminsearch(fobj, elite_pool(i,:), options);
                opt_x = max(min(opt_x, ub), lb);
                refined_pool = [refined_pool; opt_x];
                refined_fitness = [refined_fitness; fobj(opt_x)];
            end
        end
    end
    
    elite_pool = refined_pool;
    elite_fitness = refined_fitness;
end

%% 新增：去除重复解
function [unique_solutions, unique_fitness] = remove_duplicate_solutions(...
        solutions, fitness, range)
    
    if isempty(solutions)
        unique_solutions = [];
        unique_fitness = [];
        return;
    end
    
    % 归一化距离计算
    norm_solutions = solutions ./ range;
    dist_matrix = pdist2(norm_solutions, norm_solutions);
    
    % 相似性阈值
    threshold = 0.05;
    n = size(solutions,1);
    to_keep = true(n,1);
    
    for i = 1:n
        if to_keep(i)
            duplicates = find(dist_matrix(i,:) < threshold);
            duplicates = duplicates(duplicates ~= i);
            to_keep(duplicates) = false;
            
            % 保留每组相似解中最好的一个
            if ~isempty(duplicates)
                [~, best_idx] = min(fitness([i, duplicates]));
                if best_idx > 1
                    to_keep(i) = false;
                    to_keep(duplicates(best_idx-1)) = true;
                end
            end
        end
    end
    
    unique_solutions = solutions(to_keep,:);
    unique_fitness = fitness(to_keep);
end
%% 子函数2：更新精英池（修正参数传递）
function [elite_pool, elite_fitness] = updateElitePool(pop, fitness, elite_pool, elite_fitness, elite_size, lb, ub)
    candidate_pool = [elite_pool; pop];
    candidate_fitness = [elite_fitness; fitness];
    
    [sorted_fit, sort_idx] = sort(candidate_fitness);
    sorted_pool = candidate_pool(sort_idx,:);
    
    new_elite_pool = sorted_pool(1,:);
    new_elite_fitness = sorted_fit(1);
    
    for i = 2:length(sorted_fit)
        is_dominated = false;
        for j = 1:size(new_elite_pool,1)
            if norm(sorted_pool(i,:)-new_elite_pool(j,:)) < 0.1*norm(ub-lb)
                is_dominated = true;
                break;
            end
        end
        if ~is_dominated && size(new_elite_pool,1) < elite_size
            new_elite_pool = [new_elite_pool; sorted_pool(i,:)];
            new_elite_fitness = [new_elite_fitness; sorted_fit(i)];
        end
    end
    
    elite_pool = new_elite_pool;
    elite_fitness = new_elite_fitness;
end