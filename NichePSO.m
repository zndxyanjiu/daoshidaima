function [all_optima, elites] = NichePSO(obj_func, dim, lb, ub, max_iter, pop_size)
    % 参数设置
    if nargin < 6
        pop_size = min(100, 50*dim);  % 适应问题维度
    end
    w = 0.729;       % 惯性权重
    c1 = 1.49445;    % 个体学习因子
    c2 = 1.49445;    % 社会学习因子
    
    % 初始化粒子群
    particles = lb + (ub - lb) * rand(pop_size, dim);
    velocities = zeros(pop_size, dim);
    
    % 评估初始适应度
    fitness = zeros(pop_size, 1);
    for i = 1:pop_size
        fitness(i) = obj_func(particles(i, :));
    end
    
    % 初始化历史最佳
    personal_best_positions = particles;
    personal_best_fitness = fitness;
    [global_best_fitness, global_best_idx] = min(fitness);
    global_best_position = particles(global_best_idx, :);
    
    % 存储所有发现的精英解
    elites = struct('positions', {}, 'fitness', {});
    merge_threshold = 0.1 * norm(ub - lb);  % 合并相似解的阈值
    
    % 主循环
    for iter = 1:max_iter
        % 动态调整参数
        w = w * 0.99;  % 线性递减惯性权重
        
        % 获取子种群和引导粒子
        [guides, subswarm_best_pos, subswarm_best_fit] = ...
            getSubswarmGuides(particles, fitness);
        
        % 更新精英解集合
        for i = 1:size(subswarm_best_pos, 1)
            new_optimum = true;
            for j = 1:length(elites)
                if norm(subswarm_best_pos(i, :) - elites(j).positions) < merge_threshold
                    if subswarm_best_fit(i) < elites(j).fitness
                        elites(j).positions = subswarm_best_pos(i, :);
                        elites(j).fitness = subswarm_best_fit(i);
                    end
                    new_optimum = false;
                    break;
                end
            end
            if new_optimum
                elites(end+1).positions = subswarm_best_pos(i, :);
                elites(end).fitness = subswarm_best_fit(i);
            end
        end
        
        % 更新速度 - 使用三种引导信息
        for i = 1:pop_size
            % 随机选择不同的引导策略
            r = rand();
            if r < 0.5  % 50%概率使用子群引导
                social_component = guides(i, :) - particles(i, :);
            elseif r < 0.8  % 30%概率使用全局引导
                social_component = global_best_position - particles(i, :);
            else  % 20%概率使用随机精英引导
                if ~isempty(elites)
                    elite_idx = randi(length(elites));
                    social_component = elites(elite_idx).positions - particles(i, :);
                else
                    social_component = global_best_position - particles(i, :);
                end
            end
            
            velocities(i, :) = w * velocities(i, :) + ...
                c1 * rand(1, dim) .* (personal_best_positions(i, :) - particles(i, :)) + ...
                c2 * rand(1, dim) .* social_component;
        end
        
        % 应用速度限制
        max_velocity = 0.2 * (ub - lb);
        for d = 1:dim
            velocities(:, d) = min(max(velocities(:, d), -max_velocity(d)), max_velocity(d));
        end
        
        % 更新位置
        particles = particles + velocities;
        
        % 边界处理(反射边界)
        for d = 1:dim
            below = particles(:, d) < lb(d);
            particles(below, d) = 2*lb(d) - particles(below, d);
            velocities(below, d) = -velocities(below, d);
            
            above = particles(:, d) > ub(d);
            particles(above, d) = 2*ub(d) - particles(above, d);
            velocities(above, d) = -velocities(above, d);
        end
        
        % 评估新位置
        for i = 1:pop_size
            fitness(i) = obj_func(particles(i, :));
            
            % 更新个体最佳
            if fitness(i) < personal_best_fitness(i)
                personal_best_fitness(i) = fitness(i);
                personal_best_positions(i, :) = particles(i, :);
            end
        end
        
        % 更新全局最佳
        [current_best_fitness, current_best_idx] = min(fitness);
        if current_best_fitness < global_best_fitness
            global_best_fitness = current_best_fitness;
            global_best_position = particles(current_best_idx, :);
        end
        
        % 自适应参数调整
        diversity = mean(std(particles));
        if diversity < 0.05 * norm(ub - lb)
            c1 = min(2.0, c1 * 1.05);
            c2 = max(0.5, c2 * 0.95);
        elseif diversity > 0.2 * norm(ub - lb)
            c1 = max(0.5, c1 * 0.95);
            c2 = min(2.0, c2 * 1.05);
        end
        
        % 显示进度
        if mod(iter, 20) == 0
            fprintf('迭代 %d, 最佳适应度: %.4e, 精英解数量: %d, 多样性: %.4f\n', ...
                iter, global_best_fitness, length(elites), diversity);
        end
    end
    
    % 后处理: 过滤和合并相似的精英解
    all_optima = [];
    fitness_values = [];
    for i = 1:length(elites)
        all_optima = [all_optima; elites(i).positions];
        fitness_values = [fitness_values; elites(i).fitness];
    end
    
    % 根据距离聚类合并
    if ~isempty(all_optima)
        merged = true;
        while merged && size(all_optima, 1) > 1
            merged = false;
            dist_matrix = pdist2(all_optima, all_optima);
            dist_matrix(logical(eye(size(dist_matrix)))) = inf;
            min_dist = min(dist_matrix(:));
            
            if min_dist < merge_threshold
                [i, j] = find(dist_matrix == min_dist, 1);
                if fitness_values(i) < fitness_values(j)
                    all_optima(j, :) = [];
                    fitness_values(j) = [];
                else
                    all_optima(i, :) = [];
                    fitness_values(i) = [];
                end
                merged = true;
            end
        end
    end
    
    % 按适应度排序
    [fitness_values, idx] = sort(fitness_values);
    all_optima = all_optima(idx, :);
    
    % 输出结果
    fprintf('最终找到 %d 个不同的最优解:\n', size(all_optima, 1));
    for i = 1:size(all_optima, 1)
        fprintf('解 %d: 适应度=%.6f, 位置=[', i, fitness_values(i));
        fprintf('%.4f ', all_optima(i, :));
        fprintf(']\n');
    end
end