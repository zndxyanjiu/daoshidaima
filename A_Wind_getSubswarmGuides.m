function [guides, subswarm_best_positions, subswarm_best_fitness] = A_Wind_getSubswarmGuides(particles, fitness, K)
    % 获取每个粒子的引导粒子和子种群最优信息
    % 输入输出与之前相同
    
    % 1. 计算基本指标
    N = size(particles, 1);
    
    % 归一化适应度（最小化问题）
    %normalized_fitness = (fitness - min(fitness)) / (max(fitness) - min(fitness) + eps);
    normalized_fitness = (fitness - min(fitness)) / (max(fitness) - min(fitness) );

    % 计算距离矩阵和差异度

    for i=1:N
        dist_matrix(i,:) = cal_dif(K,particles,i);
    end

    diversity = mean(dist_matrix, 2);
    % normalized_diversity = (diversity - min(diversity)) / (max(diversity) - min(diversity) + eps);
    normalized_diversity = (diversity - min(diversity)) / (max(diversity) - min(diversity) );
    
    % 2. 计算小生境度量
    niche_metric = (1 - normalized_fitness) .* normalized_diversity;
    [sorted_nm, sorted_indices] = sort(niche_metric, 'descend');
    
    % 3. 确定初始种子数量
    num_seeds = max(2, ceil(N * 0.1));  % 至少2个种子，最多10%的粒子
    seeds = sorted_indices(1:num_seeds);
    
    % 4. 初始化分组结构（使用更安全的分配方式）
    subswarms = cell(num_seeds, 1);
    for i = 1:num_seeds
        subswarms{i} = seeds(i);
    end
    
    % 5. 分配剩余粒子（使用更稳健的循环方式）
    remaining_particles = setdiff(1:N, seeds);
    for i = 1:length(remaining_particles)
        current_particle = remaining_particles(i);
        
        % 计算吸引度：基于NM和距离组合
        attraction = zeros(num_seeds, 1);
        for j = 1:num_seeds
            seed_particle = seeds(j);
            attraction(j) = niche_metric(seed_particle) / (dist_matrix(current_particle, seed_particle) + eps);
        end
        
        [~, best_seed_idx] = max(attraction);
        
        % 更稳健的数组更新方式
        temp_array = subswarms{best_seed_idx};
        temp_array(end+1) = current_particle;
        subswarms{best_seed_idx} = temp_array;
    end
    
    % 6. 处理小型子群（完全重写以避免赋值问题）
    min_swarm_size = ceil(N * 0.05);  % 最小子群大小为5%
    valid_swarms = {};
    small_swarms = {};
    
    % 先分类处理
    for i = 1:length(subswarms)
        if length(subswarms{i}) >= min_swarm_size
            valid_swarms{end+1} = subswarms{i};
        else
            small_swarms{end+1} = subswarms{i};
        end
    end
    
    % 合并小型子群
    for i = 1:length(small_swarms)
        if isempty(valid_swarms)
            % 如果没有有效子群，则直接保留
            valid_swarms{1} = small_swarms{i};
        else
            % 找到最相似的有效子群
            current_small = small_swarms{i};
            min_dist = inf;
            best_match = 1;
            
            for j = 1:length(valid_swarms)
                dist = min(min(dist_matrix(current_small, valid_swarms{j})));
                if dist < min_dist
                    min_dist = dist;
                    best_match = j;
                end
            end
            
            % 安全的合并操作
            temp_valid = valid_swarms{best_match};
            valid_swarms{best_match} = [temp_valid, current_small];
        end
    end
    
    % 7. 确定每个子群的引导粒子（完全重写）
    num_groups = length(valid_swarms);
    subswarm_best_positions = zeros(num_groups, size(particles, 2));
    subswarm_best_fitness = inf(num_groups, 1);
    guides = zeros(size(particles));
    
    for i = 1:num_groups
        swarm = valid_swarms{i};
        swarm_fitness = fitness(swarm);
        
        [min_fit, best_idx] = min(swarm_fitness);
        best_particle_idx = swarm(best_idx);
        
        % 使用更安全的赋值方式
        subswarm_best_positions(i, :) = particles(best_particle_idx, :);
        subswarm_best_fitness(i) = min_fit;
        
        % 使用循环以确保正确赋值
        for j = 1:length(swarm)
            guides(swarm(j), :) = particles(best_particle_idx, :);
        end
    end
    
    % 确保所有粒子都有引导（处理可能的边缘情况）
    unassigned = find(all(guides == 0, 2));
    if ~isempty(unassigned)
        % 找到最近的已分配粒子
        for i = 1:length(unassigned)
            [~, closest] = min(dist_matrix(unassigned(i), :));
            guides(unassigned(i), :) = guides(closest, :);
        end
    end
end





  %% 差异度计算
function  dif_matrix = cal_dif(K,pop,i)
    sizepop=size(pop,1);
    FJ=size(pop,2)/2-1;
    dif_matrix=zeros(1,sizepop);
        dif1=zeros(1,sizepop);%拓扑差异度
        dp=zeros(1,sizepop);  %变电站位置差异
        for j=1:sizepop
            if j==i
                dif_matrix(j)=nan;
            else

            for p=1:FJ+1
                for q=p:FJ+1
                    if (K{i}(p,q)*K{j}(p,q)==0)&&(K{i}(p,q)+K{j}(p,q)>0)
                        dif1(j)=dif1(j)+1;%风机排布差异
                        %if K{i}(p,q)~=K{j}(p,q)
                        %    dif2(j)=dif2(j)+1;%电缆选型差异
                        %end
                    end
                end
            end
            dp(j)=sqrt((pop(i,FJ+1)-pop(j,FJ+1))^2+(pop(i,FJ+2)-pop(j,FJ+2))^2);
            dif_matrix(j)=((dif1(j)-min(dif1))/(max(dif1)-min(dif1)))+((dp(j)-min(dp))/(max(dp)-min(dp)));
            end 
        end
end
