function [solutions, fitness, stats] = PSO(func, lb, ub, options)
    %% 参数初始化
    dim = length(lb);
    pop_size = options.pop_size;
    max_iter = options.max_iter;
    
    % 种群初始化
    pop = repmat(lb, pop_size, 1) + rand(pop_size, dim) .* repmat(ub-lb, pop_size, 1);
    vel = zeros(pop_size, dim);
    fitness = arrayfun(@(i) func(pop(i,:)), 1:pop_size)';
    pbest = pop;
    pbest_fitness = fitness;
    [gbest_fitness,idx] = min(fitness);
    gbest = pop(idx,:);

    
    %% 主优化循环
    for iter = 1:max_iter
        % 1. 动态参数调整
        %w = options.w * (1 - iter/max_iter); 

        % 3. 粒子更新
        for i = 1:pop_size
   
            % PSO速度更新
            r1 = rand(1,dim);
            r2 = rand(1,dim);
            vel(i,:) = options.w*vel(i,:) + options.c1*r1.*(pbest(i,:)-pop(i,:)) + options.c2*r2.*(gbest-pop(i,:));
            
            % 位置更新与边界处理
            pop(i,:) = min(max(pop(i,:) + vel(i,:), lb), ub);
            new_fitness = func(pop(i,:));
            
            % 更新个体最优
            if new_fitness < pbest_fitness(i)
                pbest(i,:) = pop(i,:);
                pbest_fitness(i) = new_fitness;
            end
            if new_fitness < gbest_fitness
                gbest = pop(i,:);
                gbest_fitness = new_fitness;
            end
        end
        
    end
    
    solutions = gbest;
    fitness = gbest_fitness;
    stats = compute_stats(fitness);
end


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