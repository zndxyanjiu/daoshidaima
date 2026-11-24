function [solutions, fitness, stats] = NASPSO(func, lb, ub, options)
    % NASPSO - Niche Attraction-based Species PSO algorithm
    % Inputs:
    %   func    - function handle to the objective function
    %   lb      - lower bounds of search space
    %   ub      - upper bounds of search space
    %   options - algorithm parameters structure
    %
    % Outputs:
    %   solutions - found optimal solutions (one per niche)
    %   fitness   - fitness values of found solutions
    %   stats     - performance statistics
    runtime_tic = tic;
    dim = length(lb);
    n = options.pop_size;          % Particle count
    max_iter = options.max_iter;
    w = options.w;                 % Inertia weight
    c1 = options.c1;               % Cognitive coefficient
    c2 = options.c2;               % Social coefficient
    niche_radius = options.niche_radius; % Niche radius
    npeaks = 5;                    % Expected number of peaks
    
    % Search space range
    range = ub - lb;
    
    % Initialize particles
    pos = rand(n,dim) .* range + lb;
    vel = zeros(n,dim);
    pbest_pos = pos;
    pbest_val = func(pos);
    [gbest_val, gbest_idx] = min(pbest_val);
    gbest_pos = pbest_pos(gbest_idx,:);
    
    % Normalization functions
    normalize_fitness = @(f) (f-min(f)) / (max(f) - min(f) + 1e-10);
     normalize_distance = @(d, maxd)  (d / (maxd + 1e-10));
    %normalize_distance = @(d) (d-min(d)) / ((max(d)-min(d) + 1e-10));
    
    % Main optimization loop
    for iter = 1:max_iter
        % Evaluate current positions
        fit = func(pos);
        
        % Update personal bests
        better_idx = fit < pbest_val;
        pbest_pos(better_idx,:) = pos(better_idx,:);
        pbest_val(better_idx) = fit(better_idx);
        
        % Calculate pairwise distances
        dist_matrix = pdist2(pos, pos);
        max_dist = max(dist_matrix(:));
        
        % Calculate normalized fitness
        norm_fit = normalize_fitness(pbest_val);
        
        % Determine niche members for each particle
        niche_members = cell(n,1);
        for i = 1:n
            % Calculate attraction to all other particles
            attraction = zeros(n,1);
            
            for j = 1:n
                if i == j, continue; end
                norm_dist = normalize_distance(dist_matrix(i,j),max_dist);
                attraction(j) = norm_dist * norm_fit(j);
            end
            
            % Select most attractive particles as niche members
            [~, sorted_idx] = sort(attraction);
            niche_members{i} = sorted_idx(1:min(npeaks-1, n-1));
        end
        
        % Update particle velocities and positions
        for i = 1:n
            % Select social guide from niche members
            niche = niche_members{i};
            if isempty(niche)
                social_best = gbest_pos;
            else
                % model_idx = niche(randi(length(niche)));
                % social_best = pbest_pos(model_idx,:);
                [~, best_idx] = min(pbest_val(niche));
                social_best = pbest_pos(niche(best_idx), :);
            end
            
            % Update velocity
            vel(i,:) = w*vel(i,:) + c1*rand(1,dim).*(pbest_pos(i,:) - pos(i,:)) + c2*rand(1,dim).*(social_best - pos(i,:));
            
            % Limit velocity
            %vel(i,:) = min(max(vel(i,:), -0.2*range), 0.2*range);
            
            
            % Update position
            pos(i,:) = pos(i,:) + vel(i,:);
            
            % Enforce bounds
            pos(i,:) = min(max(pos(i,:), lb), ub);


        end
        
        % Update global best (for monitoring only)
        [current_best, idx] = min(fit);
        if current_best < gbest_val
            gbest_val = current_best;
            gbest_pos = pos(idx,:);
        end
    end
    
    % Extract final solutions (peaks)
    % [cluster_idx, ~] = dbscan(pbest_pos, niche_radius, 3);
    % solutions = [];
    % fitness = [];
    % for k = unique(cluster_idx(cluster_idx>0))'
    %     members = pbest_pos(cluster_idx==k,:);
    %     [max_fit, idx] = min(pbest_val(cluster_idx==k));
    %     solutions = [solutions; members(idx,:)];
    %     fitness = [fitness; max_fit];
    % end
    
    % Filter and return results
    [solutions, fitness] = filter_solutions(pbest_pos, pbest_val, options);
    stats = compute_stats(fitness);
    stats.runtime = toc;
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