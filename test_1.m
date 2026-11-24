%% 多模态优化算法测试平台 - 完整实现
clear; clc; close all;

% 1. 定义测试函数集
test_functions = {
    @(x) sum(x.^2 - 10*cos(2*pi*x) + 10, 2), 'Rastrigin Function';
    @(x) 20 + sum(x.^2, 2) - 10*sum(cos(2*pi*x), 2), 'Ackley Function'; 
    @(x) -20*exp(-0.2*sqrt(mean(x.^2,2))) - exp(mean(cos(2*pi*x),2)) + 20 + exp(1), 'Griewank Function';
    @(x) sum(abs(x).^2, 2) + prod(abs(x), 2), 'Schwefel Function';
    @(x) 0.5 + (sin(sqrt(x(:,1).^2 + x(:,2).^2)).^2 - 0.5) ./ (1 + 0.001*(x(:,1).^2 + x(:,2).^2)).^2, 'Drop-Wave Function';
    @(x) rotatedRastrigin(x), 'Rotating Rastrigin';
    @(x) layeredRosenbrock(x), 'Stratified Rosenbrock';
    @(x) compositeSchwefel(x), 'Composite Schwefel'; 
    @(x) oscillatedAckley(x), 'Oscillating Ackley';
    @(x) shiftedGriewank(x), 'Panning Griewank';
    @(x) nestedSinCos(x), 'Nested Trigonometric Function';
    @(x) fracturedLandscape(x), 'Fractured Terrain Function'
};

% 2. 参数配置
lb = [-10, -10]; ub = [10, 10];
options = struct('pop_size', 100, 'max_iter', 200, 'min_distance', 0.5, 'tol', 1e-6, ...
                 'w', 0.729, 'c1', 1.49445, 'c2', 1.49445, ...
                 'niche_radius', 0.1*norm(ub-lb), 'species_radius', 0.1*norm(ub-lb), ...
                 'F', 0.5, 'CR', 0.9);

% 3. 实验设置
num_runs = 1;
results = cell(length(test_functions), 1);

% 4. 主测试循环
for func_idx = 1:size(test_functions,1)
    current_func = test_functions{func_idx,1};
    func_name = test_functions{func_idx,2};
    
    fprintf('\n=== 测试函数 %d/%d: %s ===\n', func_idx, size(test_functions,1), func_name);
    
    % 初始化结果存储
    func_results = struct();
    func_results.AMQPSO = cell(num_runs, 1);
    func_results.NichePSO = cell(num_runs, 1);
    func_results.DNSPSO = cell(num_runs, 1);
    func_results.Multimodal_PSO = cell(num_runs, 1);  % 多模态PSO
    func_results.SpeciesPSO = cell(num_runs, 1); % 物种PSO
    func_results.func_name = func_name;
    
    for run = 1:num_runs
        fprintf('运行 %d/%d...\n', run, num_runs);
        
        % AMQPSO算法
        tic;
        [solutions_Multimodal_PSO, fitness_Multimodal_PSO, stats_Multimodal_PSO] = plot1(current_func, lb, ub, options);
        func_results.Multimodal_PSO{run} = stats_Multimodal_PSO;
        func_results.Multimodal_PSO{run}.Runtime = toc;
        
        % NichePSO算法
        tic;
        [solutions_nichepso, fitness_nichepso, stats_nichepso] = NichePSO_Brits(current_func, lb, ub, options);
        func_results.NichePSO{run} = stats_nichepso;
        func_results.NichePSO{run}.Runtime = toc;
        
        % SpeciesPSO算法 (Li et al. 2006) - 完整实现
        tic;
        [solutions_spso, fitness_spso, stats_spso] = SpeciesPSO_Li(current_func, lb, ub, options);
        func_results.SpeciesPSO{run} = stats_spso;
        func_results.SpeciesPSO{run}.Runtime = toc;

        
        
    end
    
    results{func_idx} = func_results;
    
    % 可视化对比
    if exist('solutions_Multimodal_PSO', 'var') && exist('solutions_nichepso', 'var') && exist('solutions_spso', 'var')
        plotMultiPeakResults_1(current_func, lb, ub, ...
            {solutions_Multimodal_PSO, solutions_nichepso,solutions_spso}, ...
            {fitness_Multimodal_PSO, fitness_nichepso,fitness_spso}, ...
            func_name, {'NBMA-PSO', 'Niche-PSO','Species-PSO'});
    end
%     axis tight;
% filename = sprintf('WindFarmWake_%s.png', datestr(now, 'yyyymmdd_HHMMSS'));
% exportgraphics(gcf, filename, 'Resolution', 300);
end

% 5. 保存结果
save_results_to_excel(results, 'optimization_results.xlsx');


%% ===================== 算法实现部分 =====================


% NichePSO算法 (Brits et al. 2002)
function [solutions, fitness, stats] = NichePSO_Brits(func, lb, ub, options)
    dim = length(lb);
    pop_size = options.pop_size;
    max_iter = options.max_iter;
    radius = options.niche_radius;
    
    % 初始化
    pop = repmat(lb, pop_size, 1) + rand(pop_size, dim).*(ub-lb);
    vel = zeros(pop_size, dim);
    fitness = func(pop);
    pbest = pop;
    pbest_fit = fitness;
    
    % 主循环
    for iter = 1:max_iter
        tree = KDTreeSearcher(pop); % 构建邻域树
        
        % 更新每个粒子
        for i = 1:pop_size
            % 找出半径内的邻居
            neighbors = rangesearch(tree, pop(i,:), radius);
            neighbors = neighbors{1};
            
            % 找到邻居中的最佳个体
            if ~isempty(neighbors)
                [local_best, idx] = min(pbest_fit(neighbors));
                local_guide = pbest(neighbors(idx),:);
            else
                local_guide = pbest(i,:);
            end
            
            % PSO更新
            r1 = rand(1,dim);
            r2 = rand(1,dim);
            vel(i,:) = options.w*vel(i,:) + ...
                      options.c1*r1.*(pbest(i,:)-pop(i,:)) + ...
                      options.c2*r2.*(local_guide-pop(i,:));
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
        if mod(iter,10) == 0
            [~, idx] = sort(pbest_fit);
            to_reset = idx(floor(end/2):end);
            pbest(to_reset,:) = repmat(lb,length(to_reset),1) + rand(length(to_reset),dim).*(ub-lb);
            pbest_fit(to_reset) = func(pbest(to_reset,:));
        end
    end
    
    % 小生境提取
    [cluster_idx, ~] = dbscan(pbest, radius/2, 3);
    solutions = [];
    fitness = [];
    for k = unique(cluster_idx(cluster_idx>0))'
        members = pbest(cluster_idx==k,:);
        [min_fit, idx] = min(pbest_fit(cluster_idx==k));
        solutions = [solutions; members(idx,:)];
        fitness = [fitness; min_fit];
    end
    
    % 返回结果
    [solutions, fitness] = filter_solutions(solutions, fitness, options);
    stats = compute_stats(fitness);
end


% SpeciesPSO算法 (Li et al. 2006) - 完整实现
function [solutions, fitness, stats] = SpeciesPSO_Li(func, lb, ub, options)
    dim = length(lb);
    pop_size = options.pop_size;
    max_iter = options.max_iter;
    radius = options.species_radius;
    
    % 初始化
    pop = repmat(lb, pop_size, 1) + rand(pop_size, dim).*(ub-lb);
    vel = zeros(pop_size, dim);
    fitness = func(pop);
    pbest = pop;
    pbest_fit = fitness;
    
    % 主循环
    for iter = 1:max_iter
        % 物种形成
        seeds = [];
        remaining_pop = pbest;
        remaining_fit = pbest_fit;
        
        while ~isempty(remaining_pop)
            [best_fit, best_idx] = min(remaining_fit);
            seed = remaining_pop(best_idx,:);
            seeds = [seeds; seed];
            
            % 移除该物种成员
            dists = pdist2(seed, remaining_pop);
            members = dists < radius;
            remaining_pop(members,:) = [];
            remaining_fit(members) = [];
        end
        
        % 更新每个粒子
        for i = 1:pop_size
            % 找到最近的物种中心
            if ~isempty(seeds)
                [~, nearest_seed] = min(pdist2(pop(i,:), seeds));
                guide = seeds(nearest_seed,:);
            else
                guide = pbest(i,:);
            end
            
            % PSO更新
            r1 = rand(1,dim); r2 = rand(1,dim);
            vel(i,:) = options.w*vel(i,:) + ...
                      options.c1*r1.*(pbest(i,:)-pop(i,:)) + ...
                      options.c2*r2.*(guide-pop(i,:));
            pop(i,:) = pop(i,:) + vel(i,:);
            pop(i,:) = min(max(pop(i,:), lb), ub);
            
            % 评估
            current_fit = func(pop(i,:));
            if current_fit < pbest_fit(i)
                pbest(i,:) = pop(i,:);
                pbest_fit(i) = current_fit;
            end
        end
    end
    
    % 最终物种提取
    solutions = get_species_seeds(pbest, pbest_fit, radius);
    fitness = func(solutions);
    
    % 返回结果
    [solutions, fitness] = filter_solutions(solutions, fitness, options);
    stats = compute_stats(fitness);
end

%% ===================== 辅助函数 =====================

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

function plotMultiPeakResults_1(func, lb, ub, solutions_cell, fitness_cell, func_name, alg_names)
    figure('Position', [100, 100, 1000, 800]);
    [X,Y] = meshgrid(linspace(lb(1),ub(1),200), linspace(lb(2),ub(2),200));
    Z = arrayfun(@(x,y) func([x,y]), X, Y);
    
    %% 新增底面投影色图
    min_z = min(Z(:)) - 0.1*(max(Z(:))-min(Z(:)));
    surf(X,Y,ones(size(Z))*min_z, Z, 'EdgeColor','none', 'FaceAlpha',0.3);
    hold on;
    colormap(parula);
    
    %% 原始曲面
    surf(X,Y,Z, 'EdgeColor','none', 'FaceAlpha',0.7); 
    
    %% 颜色和标记配置
    colors = lines(length(alg_names));
    markers = {'o', 's', '^', 'd', 'v', '>', '<', 'p', 'h'};
    base_size = 70;
    
    % 收集所有点用于重叠检测
    all_pts = [];
    for alg_idx = 1:length(alg_names)
        if ~isempty(solutions_cell{alg_idx})
            all_pts = [all_pts; solutions_cell{alg_idx}];
        end
    end
    
    % 检测重叠点
    if ~isempty(all_pts)
        [group_id, ~] = safe_find_overlaps(all_pts, 0.05*norm(ub-lb));
    else
        group_id = zeros(0,1);
    end
    
    % 为每组重叠点计算偏移量
    max_group = max(group_id);
    group_counts = histcounts(group_id, 1:max_group+1);
    
    for alg_idx = 1:length(alg_names)
        pts = solutions_cell{alg_idx};
        fits = fitness_cell{alg_idx};
        if isempty(pts), continue; end
        
        % 绘制真实解点
        scatter3(pts(:,1), pts(:,2), fits, base_size, ...
                colors(alg_idx,:), markers{alg_idx}, 'filled');
        
        % 绘制投影点
        for i = 1:size(pts,1)
            pt = pts(i,:);
            [~, global_idx] = ismember(pt, all_pts, 'rows');
            if global_idx == 0, continue; end
            
            if group_id(global_idx) > 0
                % 计算偏移量 - 基于组内位置
                group_num = group_id(global_idx);
                group_members = find(group_id == group_num);
                pos_in_group = find(group_members == global_idx);
                angle = 2*pi*pos_in_group/length(group_members);
                
                % 小偏移量 (原半径的1/3)
                offset = 0.01*norm(ub-lb); 
                proj_pt = pt + offset*[cos(angle), sin(angle)];
            else
                % 无重叠，直接垂直投影
                proj_pt = pt;
            end
            
            % 绘制投影点
            scatter3(proj_pt(1), proj_pt(2), min_z, base_size-10, ...
                    colors(alg_idx,:), markers{alg_idx}, 'filled');
            
            % 连接线 - 现在更接近垂直
            line([pt(1) proj_pt(1)], [pt(2) proj_pt(2)], [fits(i) min_z],...
                 'Color',[colors(alg_idx,:) 0.4], 'LineStyle','--', 'LineWidth',1.2);
        end
    end
    
    title(func_name, 'FontSize',12);
    xlabel('x1'); ylabel('x2');
    view(-45, 30); grid on; axis tight;
    
    % 图例
    h_legend = zeros(1, length(alg_names));
    for alg_idx = 1:length(alg_names)
        if ~isempty(solutions_cell{alg_idx})
            h_legend(alg_idx) = scatter3(nan, nan, nan, base_size, ...
                                       colors(alg_idx,:), markers{alg_idx}, 'filled');
        end
    end
    legend(h_legend(h_legend ~= 0), alg_names(h_legend ~= 0), 'Location','best');
end


% 重叠检测
function [group_id, centers] = safe_find_overlaps(points, radius)
    group_id = zeros(size(points,1),1);
    centers = [];
    if isempty(points), return; end
    
    next_group = 1;
    for i = 1:size(points,1)
        if group_id(i) == 0
            dists = sqrt(sum((points - points(i,:)).^2,2));
            neighbors = find(dists < radius & dists > 0);
            
            if ~isempty(neighbors)
                group_id([i; neighbors]) = next_group;
                centers(next_group,:) = mean(points([i; neighbors],:),1);
                next_group = next_group + 1;
            end
        end
    end
end

%% 保持原有的保存结果函数不变
function save_results_to_excel(results, filename)
    % 创建Excel文件
    if exist(filename, 'file')
        delete(filename);
    end
    
    % 准备数据
    header = {'Function', 'Algorithm', 'Run', 'Best', 'Worst', 'Mean', 'RMS', 'Count', 'Runtime'};
    data = cell(0, length(header));
    
    for func_idx = 1:length(results)
        func_name = results{func_idx}.func_name;
        
        % NichePSO数据
        for run = 1:length(results{func_idx}.NichePSO)
            stats = results{func_idx}.NichePSO{run};
            if ~isempty(stats.output_table)
                new_row = {func_name, 'NichePSO', run, ...
                          stats.output_table.Best, stats.output_table.Worst, ...
                          stats.output_table.Mean, stats.output_table.RMS, ...
                          stats.output_table.Count, stats.Runtime};
                data = [data; new_row];
            end
        end
        
        % DNSPSO数据
        for run = 1:length(results{func_idx}.Multimodal_PSO)
            stats = results{func_idx}.Multimodal_PSO{run};
            if ~isempty(stats.output_table)
                new_row = {func_name, 'Multimodal_PSO', run, ...
                          stats.output_table.Best, stats.output_table.Worst, ...
                          stats.output_table.Mean, stats.output_table.RMS, ...
                          stats.output_table.Count, stats.Runtime};
                data = [data; new_row];
            end
        end
        for run = 1:length(results{func_idx}.SpeciesPSO)
            stats = results{func_idx}.SpeciesPSO{run};
            if ~isempty(stats.output_table)
                new_row = {func_name, 'SpeciesPSO', run, ...
                          stats.output_table.Best, stats.output_table.Worst, ...
                          stats.output_table.Mean, stats.output_table.RMS, ...
                          stats.output_table.Count, stats.Runtime};
                data = [data; new_row];
            end
        end
    end
    
    % 写入Excel
    writecell([header; data], filename);
    
    fprintf('结果已保存到 %s\n', filename);
end
%% ===================== 测试函数定义 =====================

function y = rotatedRastrigin(x)
    T = [0.707 -0.707; 0.707 0.707];
    z = x * T;
    y = sum(z.^2 - 10*cos(2*pi*z) + 10, 2);
end

function y = layeredRosenbrock(x)
    y = sum(100*(x(:,2:end)-x(:,1:end-1).^2).^2 + (1-x(:,1:end-1)).^2, 2) + ...
        5*sum(sin(pi*x).^2, 2);
end

function y = compositeSchwefel(x)
    z = x + 420.9687*sin(sqrt(abs(x)));
    y = 418.9829*size(x,2) - sum(z.*sin(sqrt(abs(z))), 2) + 0.01*sum(x.^2, 2);
end

function y = oscillatedAckley(x)
    sum1 = sum(x.^2,2);
    sum2 = sum(cos(2.5*pi*x),2);
    y = -20*exp(-0.2*sqrt(sum1/2)) - exp(sum2/2) + 20 + exp(1) + 0.1*sum(sin(10*pi*x).^2,2);
end

function y = shiftedGriewank(x)
    x_shift = x - 2.5;
    y = 1/4000*sum(x_shift.^2,2) - prod(cos(x_shift./sqrt(1:size(x,2))),2) + 1;
end

function y = nestedSinCos(x)
    y = sum(sin(4*pi*x).^3 - cos(2*pi*x).^2 + 0.1*x.^2, 2);
end

function y = fracturedLandscape(x)
    y = sum(abs(x).*sin(abs(x)), 2) + 0.1*sum(x.^2, 2);
end
