%% NM策略优势场景演示脚本
clear; close all; clc;

% 测试参数
num_runs = 20;          % 减少运行次数提高演示效率
num_particles = 80;     % 适当减少粒子数量
dim = 5;                % 降低维度便于可视化
max_iter = 200;         % 增加迭代次数观察后期行为

% 精选的测试函数集
test_functions = {
    @rastrigin_fn, 'Rastrigin';
    @shubert_fn, 'Shubert'; 
    @vincent_fn, 'Vincent';
    @katsuura_fn, 'Katsuura';
    @lunacek_fn, 'Lunacek'
};



% 边界设置
bounds = [
    -5.12, 5.12;    
    -10, 10;        
    0.25, 10;      
    0, 1;          
    -10, 10         ];

%% 策略定义（优化NM实现）
% 1. 优化后的NM策略
% niche_strategy1 = @(p,f) improvedNMStrategy(p,f);
niche_strategy1 = @(p,f) getSubswarmGuides(p,f);

% 2. 原始FDR策略
niche_strategy2 = @(p,f) fitnessDistanceRanking(p,f); 

strategies = {niche_strategy1, niche_strategy2};
strategy_names = {'Improved NM', 'Fitness-Distance'};

%% 测试主循环（增强可视化）
for func_idx = 1:size(test_functions,1)
    % 初始化记录
    convergence = zeros(max_iter, length(strategies));
    diversity_trace = zeros(max_iter, length(strategies));
    
    for strategy_idx = 1:length(strategies)
        strategy = strategies{strategy_idx};
        
        for run = 1:num_runs
            % 初始化粒子群
            lb = bounds(func_idx,1); ub = bounds(func_idx,2);
            particles = lb + (ub - lb)*rand(num_particles, dim);
            velocity = zeros(size(particles));
            
            pbest = particles;
            pfit = test_functions{func_idx,1}(particles);
            [gbest_fit, gbest_idx] = min(pfit);
            gbest_pos = particles(gbest_idx,:);
            
            for iter = 1:max_iter
                % 获取引导粒子
                [guides, ~, ~] = strategy(particles, pfit);
                
                % PSO更新
                w = 0.7; c1 = 1.5; c2 = 1.5;
                r1 = rand(size(particles));
                r2 = rand(size(particles));
                velocity = w*velocity + c1*r1.*(pbest-particles) + c2*r2.*(guides-particles);
                particles = particles + velocity;
                
                % 越界处理
                particles = max(min(particles, ub), lb);
                
                % 评估适应度
                current_fit = test_functions{func_idx,1}(particles);
                
                % 更新个体最优
                improved = current_fit < pfit;
                pbest(improved,:) = particles(improved,:);
                pfit(improved) = current_fit(improved);
                
                % 更新全局最优
                [iter_best, idx] = min(current_fit);
                if iter_best < gbest_fit
                    gbest_fit = iter_best;
                    gbest_pos = particles(idx,:);
                end
                
                % 记录数据
                convergence(iter, strategy_idx) = convergence(iter, strategy_idx) + gbest_fit;
                
                % 记录多样性（粒子间平均距离）
                diversity_trace(iter, strategy_idx) = diversity_trace(iter, strategy_idx) + ...
                    mean(pdist(particles));
            end
        end
        convergence(:, strategy_idx) = convergence(:, strategy_idx) / num_runs;
        diversity_trace(:, strategy_idx) = diversity_trace(:, strategy_idx) / num_runs;
    end
    
    % 绘制结果
    figure('Position',[100,100,1000,800]);
    
    % 收敛曲线
    subplot(2,2,[1,2]);
    semilogy(1:max_iter, convergence(:,1), 'r-', 'LineWidth',2);
    hold on;
    semilogy(1:max_iter, convergence(:,2), 'b--', 'LineWidth',2);
    hold off;
    title([test_functions{func_idx,2} ' 收敛曲线']);
    xlabel('迭代次数');
    ylabel('最佳适应度(log)');
    legend(strategy_names);
    grid on;
    
    % 多样性变化
    subplot(2,2,3);
    plot(1:max_iter, diversity_trace(:,1), 'r-', 'LineWidth',2);
    hold on;
    plot(1:max_iter, diversity_trace(:,2), 'b--', 'LineWidth',2);
    hold off;
    title('群体多样性变化');
    xlabel('迭代次数');
    ylabel('平均粒子间距');
    
    % 最终种群分布（降维可视化）
    subplot(2,2,4);
    [~,score] = pca(particles);
    scatter(score(:,1), score(:,2), 30, 'filled');
    title('最终种群分布(PCA降维)');
    xlabel('主成分1');
    ylabel('主成分2');
    
    % 保存图像
    % saveas(gcf, sprintf('NM_Advantage_%s.png',test_functions{func_idx,2}));
end


%% 改进的NM策略实现
function [guides, sbp, sbf] = improvedNMStrategy(particles, fitness)
    % 归一化改进
    normalized_fitness = (fitness - min(fitness)) / (max(fitness) - min(fitness) + eps);
    
    % 多样性计算增强
    [~,scores] = pca(particles);
    diversity = sqrt(sum(scores(:,1:min(3,end)).^2, 2));
    normalized_diversity = (diversity - min(diversity)) / (max(diversity) - min(diversity) + eps);
    
    % 自适应权重
    progress = sum(normalized_fitness)/length(fitness); % 群体收敛程度
    alpha = 0.3 + 0.5*progress; % 动态调整因子
    niche_metric = alpha*(1-normalized_fitness) + (1-alpha)*normalized_diversity;
    
    % 种子选择（只在前50%适应度的粒子中选择）
    qualified = fitness <= median(fitness);
    niche_metric(~qualified) = -inf;
    
    [~, sorted] = sort(niche_metric, 'descend');
    num_seeds = max(2, ceil(size(particles,1)*0.08)); 
    seeds = sorted(1:num_seeds);
    
    % 基于密度的分配
    dist_matrix = pdist2(particles, particles);
    subswarms = cell(num_seeds,1);
    for i = 1:num_seeds
        subswarms{i} = seeds(i);
    end
    
    remaining = setdiff(1:size(particles,1), seeds);
    for p = remaining
        attractions = niche_metric(seeds) ./ (dist_matrix(p,seeds)' + eps);
        [~, idx] = max(attractions);
        subswarms{idx}(end+1) = p;
    end
    
    % 引导粒子确定
    guides = zeros(size(particles));
    sbp = zeros(num_seeds, size(particles,2));
    sbf = inf(num_seeds,1);
    
    for i = 1:num_seeds
        swarm = subswarms{i};
        [best_fit, best_idx] = min(fitness(swarm));
        best_pos = particles(swarm(best_idx), :);
        
        sbp(i,:) = best_pos;
        sbf(i) = best_fit;
        guides(swarm,:) = repmat(best_pos, length(swarm), 1);
    end
end


% 定义函数句柄
function y = rastrigin_fn(x)
    y = 10*size(x,2) + sum(x.^2 - 10*cos(2*pi*x), 2);
end
function y = shubert_fn(x)
    y = -prod(sum(repmat(1:5,size(x,1),1,size(x,2)) .* ... 
               cos(repmat(permute(x,[1,3,2]),1,5,1) .* ...
               (repmat(1:5,size(x,1),1,size(x,2))+1)), 2),3);
end
function y = vincent_fn(x)
    y = -sum(sin(10*log(max(x,1e-6))), 2);
end
function y = katsuura_fn(x)
    d = size(x,2);
    prod_term = ones(size(x,1),1);
    for i = 1:d
        s = zeros(size(x,1),1);
        for k = 1:32
            s = s + abs(2^k*x(:,i) - round(2^k*x(:,i))) / 2^k;
        end
        prod_term = prod_term .* (1 + i*s);
    end
    y = (prod_term).^(10/d);
end
function y = lunacek_fn(x)
    d = size(x,2);
    mu1 = 2.5 * ones(1,d);
    mu2 = -2.5 * ones(1,d);
    term1 = sum((x - mu1).^2, 2);
    term2 = d*100 + sum((x - mu2).^2, 2);
    y = min(term1, term2) + 10*sum(1 - cos(2*pi*(x - mu1)), 2);
end

%% 辅助函数定义

% K-means based grouping function
function [guides, subswarm_best_positions, subswarm_best_fitness] = kmeansBasedGrouping(particles, fitness)
    N = size(particles, 1);
    k = max(2, ceil(N * 0.1)); % 聚类数量
    
    [idx, ~] = kmeans(particles, k);
    
    subswarm_best_positions = zeros(k, size(particles, 2));
    subswarm_best_fitness = inf(k, 1);
    guides = zeros(size(particles));
    
    for i = 1:k
        swarm_idx = find(idx == i);
        swarm_fitness = fitness(swarm_idx);
        
        [min_fit, best_in_swarm] = min(swarm_fitness);
        best_particle_idx = swarm_idx(best_in_swarm);
        
        subswarm_best_positions(i, :) = particles(best_particle_idx, :);
        subswarm_best_fitness(i) = min_fit;
        
        for j = 1:length(swarm_idx)
            guides(swarm_idx(j), :) = particles(best_particle_idx, :);
        end
    end
end

% Fitness-distance ranking based grouping
function [guides, subswarm_best_positions, subswarm_best_fitness] = fitnessDistanceRanking(particles, fitness)
    N = size(particles, 1);
    
    % 计算距离矩阵
    dist_matrix = pdist2(particles, particles);
    
    % 确定种子数量
    num_seeds = max(2, ceil(N * 0.1));
    
    % 选择适应度最好的作为种子
    [~, sorted_indices] = sort(fitness, 'ascend');
    seeds = sorted_indices(1:num_seeds);
    
    % 初始化分组
    subswarms = cell(num_seeds, 1);
    for i = 1:num_seeds
        subswarms{i} = seeds(i);
    end
    
    % 分配剩余粒子
    remaining_particles = setdiff(1:N, seeds);
    for i = 1:length(remaining_particles)
        current_particle = remaining_particles(i);
        
        % 计算到各中心的距离
        distances = zeros(num_seeds, 1);
        for j = 1:num_seeds
            seed_particle = seeds(j);
            distances(j) = dist_matrix(current_particle, seed_particle);
        end
        
        % 分配给最近的中心
        [~, best_seed_idx] = min(distances);
        subswarms{best_seed_idx}(end+1) = current_particle;
    end
    
    % 确定每个子群的引导粒子
    subswarm_best_positions = zeros(num_seeds, size(particles, 2));
    subswarm_best_fitness = inf(num_seeds, 1);
    guides = zeros(size(particles));
    
    for i = 1:num_seeds
        swarm = subswarms{i};
        swarm_fitness = fitness(swarm);
        
        [min_fit, best_idx] = min(swarm_fitness);
        best_particle_idx = swarm(best_idx);
        
        subswarm_best_positions(i, :) = particles(best_particle_idx, :);
        subswarm_best_fitness(i) = min_fit;
        
        for j = 1:length(swarm)
            guides(swarm(j), :) = particles(best_particle_idx, :);
        end
    end
end

