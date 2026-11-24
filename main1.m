%两阶段pso，slbest+sgbest，二阶段不更新sgbest
%二阶段只优化电缆选型
clear all 
clc
N=1;
tic
%    while N<10

Solution_no=100;    %种群数量  
sizepop=100;
M_Iter=1000;       %迭代次数
maxgen=1000;
FJ=27;
a=2;
h=1*sizepop;%种群最大个体数
l=0.1;
l1=0.8;

%种群初始化
x(2:FJ+1)=xlsread('桂山数据.xlsx','A2:A28');
y(2:FJ+1)=xlsread('桂山数据.xlsx','B2:B28');
[~,Ir,~]=Current1();
% Ir=ones(1,FJ).*164.96;
popmax1=FJ+1;
popmin2=0;
popmax2=6000;
popmin3=1;
popmax3=6;
popmax=zeros(1,FJ);
for i=1:FJ
    popmax(i)=(popmax1-i)*i;
end
popmin=1;
c1 = 2;
c2 = 2;
w=0.9;
Vmax1=50;
Vmin1=-50; 
% Vmax2=1000;
% Vmin2=-1000; 
% Vmax3=2;
% Vmin3=-2;
Vmax2=500;
Vmin2=-500; 
Vmax3=1;
Vmin3=-1;
for i = 1:Solution_no
%      for j=1:FJ
%          pop(i,j)=round(popmin+(popmax(j)-popmin)*rand);  %随机初始化电缆连接
%      end
%      for j=FJ+1:FJ+2
%          pop(i,j)=popmin2+(popmax2-popmin2)*rand;  %随机初始化变电站位置
%      end
%      for j=FJ+3:2*FJ+2
%          pop(i,j)=round(popmin3+(popmax3-popmin3)*rand);  %随机初始化电缆型号
%      end  
    [uu,vv,order,A1,ii1]=start();
    [S1] = mst2(uu,vv,order,Ir);
    for k1=1:FJ
        S3((find(A1(2,:)==k1+1)))=S1(k1);
    end

    for j=1:FJ
        pop(i,j)=order(j);  %由MST解初始化
    end
        pop(i,FJ+1)=uu;  %中心位置初始化
        pop(i,FJ+2)=vv;
        pop(i,FJ+3:2*FJ+2)=S3; 
        V(i,1:FJ)=100*rand(1,FJ)-50; %随机初始化速度
        %V(i,FJ+1:2*FJ+2)=0;
        %V(i,FJ+1:FJ+2)=1000*rand(1,2)-500; 
        V(i,FJ+3:2*FJ+2)=2*rand(1,FJ)-1;
end
pop0=pop;
%计算初始适应度值
fitness = zeros(Solution_no,1);
for i = 1:Solution_no
   %[~,~,fitness(i),~,~,~,~,~]=  fit_ao(pop(i,:),Ir,x,y);
   [S2b{i},rb{i},fitness(i),~,~,~,~,~]=  fit_ao(pop(i,:),Ir,x,y);
   for k=1:length(rb{i}(1,:))
        K{i}(rb{i}(1,k),rb{i}(2,k))=S2b{i}(k);
        K{i}(rb{i}(2,k),rb{i}(1,k))=S2b{i}(k);
    end
end
 [fitness, index]= sort(fitness);%排序
GBestF = fitness(1);%全局最优适应度值
for i = 1:Solution_no
    pop(i,:) = pop0(index(i),:);
end
curve=zeros(1,M_Iter);
%GBestX  = pop(1,:);%全局最优位置
%-----------------------------
[bestfitness,bestindex]=min(fitness);
zbest=pop(bestindex,:);   %全局最佳
gbest=pop;    %个体最佳
fitnessgbest=fitness;   %个体最佳适应度值
fitnesszbest=bestfitness;   %全局最佳适应度值
%%
for t = 1: M_Iter
if t<=l*M_Iter

    SGBEST=[];
    SGBESTK=[];
    SGBESTF=[];
%% 
    for i=1:Solution_no
        if fitness(i)==min(fitness)
            slbest(i,:)=pop(i,:);
            continue
        else
        Fit=zeros(1,Solution_no);
        dif=zeros(1,Solution_no);
        dif1=zeros(1,Solution_no);
        %dif2=zeros(1,Solution_no);
        for j=1:sizepop
            if j==i
                dif(j)=0;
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
            %dif{i}(j)=dif{i}(j)/(2*(FJ+1))+dp/D;
            dif(j)=((dif1(j)-min(dif1))/(max(dif1)-min(dif1))+(dp(j)-min(dp))/(max(dp)-min(dp)))/a;
            end
            Fit(j)=dif(j)*fitness(j);
            %Fit(j)=dif(j)+((fitness(i)-fitness(j))/(max(fitness)-min(fitness)));
            %Fit(j)=dif(j)*(fitness(j)-fitness(i));

        end
        [~,ind]=sort(Fit);
        for j=2:sizepop
            if fitness(ind(j))<fitness(i)
                slbest(i,:)=pop(ind(j),:);
                break
            end
        end
        dif=[];
        dif1=[];
        %dif2=[];
        Fit=[];
        ind=[];
    end
    end
    sgbestf=fitness;
    sgbest=slbest;
    partical=[pop,slbest,sgbest,gbest,fitnessgbest,V,sgbestf];%(fitnessgbest)
%%
if t==l*M_Iter
    count2=0;
    partical0=[];
    while isempty(partical)==0
        count2=count2+1;
        [~,ind]=sort(fitness);
        SGBEST(count2,:)=partical(ind(1),1:2*FJ+2);
        SGBESTK{count2}=K{ind(1)};
        SGBESTF(count2)=fitness(ind(1));
        tempPartical(1,:)=partical(ind(1),:);
        tempFit=zeros(1,1);
        tempFit(1,1)=SGBESTF(count2);
        partical(ind(1),:)=[];
        fitness(ind(1))=[];
        K{ind(1)}=[];
        K(cellfun(@isempty, K)) = [];
        ind=[];
        %%
        for i=1:size(tempPartical,1)
            if length(tempFit)>=h
                break
            end
            while any(all(partical(:,2*FJ+3:4*FJ+4)==tempPartical(i,1:2*FJ+2),2))
                                %找出该个体
                position=find(ismember(partical(:,2*FJ+3:4*FJ+4),tempPartical(i,1:2*FJ+2),"rows"),1);
                tempPartical1(1,:)=partical(position,:);     
   
                tempFit(length(tempFit)+1)=fitness(position);
                
                tempPartical=[tempPartical;tempPartical1];
                partical(position,:)=[];
                fitness(position)=[];

                K{position}=[];
                K(cellfun(@isempty, K)) = [];

                tempPartical1=[];
                position=[];
                tp=[];
            end
        end
        [~,ind]=sort(tempFit);
        SGBESTlowF(count2)=tempFit(ind(end));
        SGBEST(count2,:)=tempPartical(ind(1),1:2*FJ+2);
        SGBESTF(count2)=min(tempFit);
        for j=1:size(tempPartical,1)
            tempPartical(j,4*FJ+5:6*FJ+6)=SGBEST(count2,:);
            tempPartical(j,10*FJ+12)=SGBESTF(count2);
        end
        ind=[];
        
        

        if count2>1
            dif=zeros(1,count2-1);
        dif1=zeros(1,count2-1);
        %dif2=zeros(1,count2-1);
        dp=zeros(1,count2-1);
        for j=1:count2-1
            for p=1:FJ+1
                for q=p:FJ+1
                    if (SGBESTK{count2}(p,q)*SGBESTK{j}(p,q)==0)&&(SGBESTK{count2}(p,q)+SGBESTK{j}(p,q)>0)  
                        dif1(j)=dif1(j)+1;%风机排布差异
                        %if SGBESTK{count2}(p,q)~=SGBESTK{j}(p,q)
                        %    dif2(j)=dif2(j)+1;%电缆选型差异
                        %end
                    end
                end
            end
            dp(j)=sqrt((SGBEST(count2,FJ+1)-SGBEST(j,FJ+1))^2+(SGBEST(count2,FJ+2)-SGBEST(j,FJ+2))^2);
            dif(j)=((dif1(j)-min(dif1))/(max(dif1)-min(dif1))+(dp(j)-min(dp))/(max(dp)-min(dp)))/a;
        end
            [~,ind]=sort(dif);
            if SGBESTF(count2)>SGBESTlowF(ind(1))
                for j=1:size(tempPartical,1)
                    tempPartical(j,4*FJ+5:6*FJ+6)=SGBEST(ind(1),:);
                    tempPartical(j,10*FJ+12)=SGBESTF(ind(1));
                end
                SGBEST(count2,:)=[];
                SGBESTK{count2}=[];
                SGBESTK(cellfun(@isempty, SGBESTK)) = [];
                SGBESTF(count2)=[];
                SGBESTlowF(count2)=[];
                count2=count2-1;             
            end
            ind=[];
        end
        partical0=[partical0;tempPartical];
        tempPartical=[];
        tempFit=[];
        dif=[];
        dif1=[];
        %dif2=[];
        dp=[];
    end
    partical=partical0;
    N(t)=size(SGBEST,1);%小生境个数
end
        


%%
%粒子群优化
    
    pop=partical(:,1:2*FJ+2);
    slbest=partical(:,2*FJ+3:4*FJ+4);
    sgbest=partical(:,4*FJ+5:6*FJ+6);
    gbest=partical(:,6*FJ+7:8*FJ+8);
    fitnessgbest=partical(:,8*FJ+9);
    V=partical(:,8*FJ+10:10*FJ+11);
    sgbestf=partical(:,10*FJ+12);
fitness = zeros(Solution_no,1);
for i = 1:Solution_no
   %[~,~,fitness(i),~,~,~,~,~]=  fit_ao(pop(i,:),Ir,x,y);
   [S2b{i},rb{i},fitness(i),~,~,~,~,~]=  fit_ao(pop(i,:),Ir,x,y);
   for k=1:length(rb{i}(1,:))
        K{i}(rb{i}(1,k),rb{i}(2,k))=S2b{i}(k);
        K{i}(rb{i}(2,k),rb{i}(1,k))=S2b{i}(k);
    end
end
end
%%
 if t<l*maxgen
    guide=slbest;
 else
    guide=sgbest;
 end
 %guide=slbest;
 for  i=1:sizepop
            %if t<l1*maxgen
                V(i,:) = (1-t/M_Iter )*V(i,:) + c1*rand*(gbest(i,:) - pop(i,:))+c2*(guide(i,:) - pop(i,:))*rand;
            %else
            %    V(i,:) = (1-t/M_Iter )*V(i,:) + c1*rand*(gbest(i,:) - pop(i,:))+c2*(zbest(1,:) - pop(i,:))*rand;
            %    V(i,1:FJ+2)=0;
            %end
            %            V(i,:) = (1-t/M_Iter )*V(i,:) + c1*z(t+1)*(gbest(i,:) - pop(i,:))+c2*(zbest - pop(i,:))*z(t+1);
            V(i,find(V(i,1:FJ)>Vmax1))=Vmax1;
            V(i,find(V(i,1:FJ)<Vmin1))=Vmin1;
            V(i,find(V(i,FJ+1:FJ+2)>Vmax2)+FJ)=Vmax2;
            V(i,find(V(i,FJ+1:FJ+2)<Vmin2)+FJ)=Vmin2;
            V(i,find(V(i,FJ+3:2*FJ+2)>Vmax3)+FJ+2)=Vmax3;
            V(i,find(V(i,FJ+3:2*FJ+2)<Vmin3)+FJ+2)=Vmin3;

            if rand <1
                for m=1:FJ
                    pop(i,m)=round(pop(i,m)+V(i,m));
                end
                for m=FJ+1:FJ+2
                    pop(i,m)=pop(i,m)+V(i,m);
                end
                for m=FJ+3:2*FJ+2
                    pop(i,m)=round(pop(i,m)+V(i,m));
                end
%         end
                for k=1:FJ
                    if pop(i,k)>popmax(k)
                       pop(i,k)=popmax(k);
                    elseif pop(i,k)<popmin
                           pop(i,k)=popmin;
                    end       
                end
                for k=FJ+1:FJ+2
                    if pop(i,k)>popmax2
                       pop(i,k)=popmax2;
                    elseif pop(i,k)<popmin2
                           pop(i,k)=popmin2;
                    end
                end
                for k=FJ+3:2*FJ+2
                    if pop(i,k)>popmax3
                       pop(i,k)=popmax3;
                    elseif pop(i,k)<popmin3
                           pop(i,k)=popmin3;
                    end
                end        
                
          else
                %-------------------------------------------------------------------------------------
           %     pop(i,:)=zbest.*Levy(dim)+rand*pop((floor(Solution_no*rand()+1)),:)+(Y-X)*rand;   
                for m=1:FJ
                    pop(i,m)=round(pop(i,m)+V(i,m));
                end
                for m=FJ+1:FJ+2
                    pop(i,m)=pop(i,m)+V(i,m);
                end
                for m=FJ+3:2*FJ+2
                    pop(i,m)=round(pop(i,m)+V(i,m));
                end
%         end
                for k=1:FJ
                    if pop(i,k)>popmax(k)
                       pop(i,k)=popmax(k);
                    elseif pop(i,k)<popmin
                           pop(i,k)=popmin;
                    end       
                end
                for k=FJ+1:FJ+2
                    if pop(i,k)>popmax2
                       pop(i,k)=popmax2;
                    elseif pop(i,k)<popmin2
                           pop(i,k)=popmin2;
                    end
                end
                for k=FJ+3:2*FJ+2
                    if pop(i,k)>popmax3
                       pop(i,k)=popmax3;
                    elseif pop(i,k)<popmin3
                           pop(i,k)=popmin3;
                    end
                end
            end


%[s1] = dianlan(pop(i,1:FJ+2),Ir,x,y);
%    for k1=1:FJ
%        s3((find(A1(2,:)==k1+1)))=s1(k1);
%    end
%pop(i,FJ+3:2*FJ+2)=s3; 
%s1=[];
%s3=[];



            [S2b{i},rb{i},fitness(i),~,~,~,~,~]=fit_ao(pop(i,:),Ir,x,y);
            for k=1:length(rb{i}(1,:))
               K{i}(rb{i}(1,k),rb{i}(2,k))=S2b{i}(k);
               K{i}(rb{i}(2,k),rb{i}(1,k))=S2b{i}(k);
            end
            if fitness(i) < fitnessgbest(i)
               gbest(i,:) = pop(i,:);
               fitnessgbest(i) = fitness(i);

            end
            if t>=l*M_Iter
            if fitness(i) < sgbestf(i)
                d=find(ismember(SGBEST(:,:),sgbest(i,:),"rows"));
                SGBEST(size(SGBEST,1)+1,:)=pop(i,:);
                    SGBESTF(size(SGBESTF,2)+1)=fitness(i);
                    SGBEST(d,:)=[];
                    SGBESTF(d)=[]; 
                pos=find(ismember(sgbest(:,1:2*FJ+2),sgbest(i,1:2*FJ+2),"rows"));
                for j=1:length(pos)
                    sgbest(pos(j),:)=pop(i,:);
                    sgbestf(pos(j))=fitness(i);
                end
                sgbestf(i)=fitness(i);
                sgbest(i,:)=pop(i,:);
                pos=[];
            end
            end
            if fitness(i) < fitnesszbest
               zbest = pop(i,:);
               fitnesszbest = fitness(i);
            end      
 end
%GBestX=zbest ;
GBestF=fitnesszbest; 
 %-------------------------------------------------------------------------------------

%     for i=1:Solution_no
%     [~,~,fitness_new(i),~,~,~,~,~] = fit_ao(pop_new(i,:),Ir,x,y);
%     end
    %-------------------------------------------------------------------------------------
    if mod(t,100)==0
        display(['At iteration ', num2str(t), ' the best solution fitness is ', num2str(GBestF)]);
    end
    %排序更新
%    [fitness, index]= sort(fitness);%排序
%    for j = 1:Solution_no
%       pop(j,:) = pop(index(j),:);
%    end
   curve(t) = GBestF;  
 % curve(N,t) = GBestF;
end    
    %排序更新
     figure(1)
% subplot(3,3,N)
plot(curve)
title(['适应度曲线 ' '终止次数=' num2str(M_Iter)]);
xlabel('进化代数');
ylabel('适应度')
box off
for i=1:size(SGBEST,1)
[S2b,rb,~,Zb(i),Cb(i),Srb,Llb(i),LPb(i)] = fit_ao(SGBEST(i,:),Ir,x,y);
% [S2b,rb,~,Zb,Cb,Srb,Llb,LPb] = fit_ao(GBestX,Ir,x,y);
%figure(3*N-2)

x(1)=SGBEST(i,FJ+1);y(1)=SGBEST(i,FJ+2);
%  figure(3*N-1)
 figure(i+1)
scatter(x(2:FJ+1),y(2:FJ+1),5,'k');
hold on;
scatter(x(1),y(1),'g','filled');
 for  ii=1:length(x)
 text(x(ii),y(ii),num2str(ii));
 end
 K=zeros(FJ+1,FJ+1);
for i=1:length(rb(1,:))
    K(rb(1,i),rb(2,i))=1;
end
T1=zeros(FJ+1,FJ+1);
a1=find(S2b==1);
b1=[];
for i=1:length(a1)
b1=[b1,(find(rb(2,:)==a1(i)+1))];
end
if ~isempty(b1)
for i=1:length(b1)
T1(rb(1,b1(i)),rb(2,b1(i)))=1;
end
end
gplot(T1,[x',y'],'b');
T2=zeros(FJ+1,FJ+1);
a2=find(S2b==2);
b2=[];
for i=1:length(a2)
b2=[b2,(find(rb(2,:)==a2(i)+1))];
end
if ~isempty(b2)
for i=1:length(b2)
T2(rb(1,b2(i)),rb(2,b2(i)))=1;
end
end
gplot(T2,[x',y'],'g');
T3=zeros(FJ+1,FJ+1);
a3=find(S2b==3);
b3=[];
for i=1:length(a3)
b3=[b3,(find(rb(2,:)==a3(i)+1))];
end
if ~isempty(b3)
for i=1:length(b3)
T3(rb(1,b3(i)),rb(2,b3(i)))=1;
end
end
gplot(T3,[x',y'],'m');
T4=zeros(FJ+1,FJ+1);
a4=find(S2b==4);
b4=[];
for i=1:length(a4)
b4=[b4,(find(rb(2,:)==a4(i)+1))];
end
if ~isempty(b4)
for i=1:length(b4)
T4(rb(1,b4(i)),rb(2,b4(i)))=1;
end
end
gplot(T4,[x',y'],'y');
T5=zeros(FJ+1,FJ+1);
a5=find(S2b==5);
b5=[];
for i=1:length(a5)
b5=[b5,(find(rb(2,:)==a5(i)+1))];
end
if ~isempty(b5)
for i=1:length(b5)
T5(rb(1,b5(i)),rb(2,b5(i)))=1;
end
end
gplot(T5,[x',y'],'r');
T6=zeros(FJ+1,FJ+1);
a6=find(S2b==6);
b6=[];
for i=1:length(a6)
b6=[b6,(find(rb(2,:)==a6(i)+1))];
end
if ~isempty(b6)
for i=1:length(b6)
T6(rb(1,b6(i)),rb(2,b6(i)))=1;
end
end
gplot(T6,[x',y'],'k');
for i=1:length(Srb)-1
Srb(i)=Srb(i+1);
end
% figure(3*N)

end
  toc
function o=Levy(d)
beta=1.5;
sigma=(gamma(1+beta)*sin(pi*beta/2)/(gamma((1+beta)/2)*beta*2^((beta-1)/2)))^(1/beta);
u=randn(1,d)*sigma;v=randn(1,d);step=u./abs(v).^(1/beta);
o=step;
end 
