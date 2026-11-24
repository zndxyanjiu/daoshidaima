function [solutions, fitness, stats] = A_Multimodal_PSO(func, lb, ub, options)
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
        
        % 2. 小生境分组（核心改进）
        %if mod(iter,10) == 0 || iter == 1
            [guides, sub_best_pos, sub_best_fit] = getSubswarmGuides(pop, fitness);
        %end
        
        % 3. 粒子更新
        for i = 1:pop_size
            % 选择引导粒子（优先使用子群最优）
            %  if iter<0.1*max_iter
            %      FX = best_attractive(i,:);
            % else
                 FX = guides(i,:);
            % end
            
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
        
        % % 4. 种群维护
        % if mod(iter,20) == 0
        %     reset_idx = fitness > median(fitness); % 重置适应度较差的50%
        %     pop(reset_idx,:) = repmat(lb,sum(reset_idx),1) + rand(sum(reset_idx),dim).*(ub-lb);
        %     fitness(reset_idx) = arrayfun(@(i) func(pop(i,:)), find(reset_idx));
        % end
    end
    [guides, sub_best_pos, sub_best_fit] = getSubswarmGuides(pop, fitness);
    
    solutions = sub_best_pos;
    fitness = sub_best_fit;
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