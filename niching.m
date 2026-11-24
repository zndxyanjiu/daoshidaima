if t<=l*M_Iter
    SGBEST=[];
    SGBESTK=[];
    SGBESTF=[];
%% 
%电缆拓扑差异
    for i=1:Solution_no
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
                dif(j)=((dif1(j)-min(dif1))/(max(dif1)-min(dif1)));
            end
            Fit(j)=dif(j)*fitness(j);
            %Fit(j)=dif(j)*(fitness(j)-fitness(i));

        end
        [~,ind]=sort(Fit);
        if fitness(ind(2))<fitness(i)
            slbest1(i,:)=pop(ind(2),:);
        else
            slbest1(i,:)=pop(i,:);
        end
        dif=[];
        dif1=[];
        Fit=[];
        ind=[];
    end
%%
%
    sgbestf=fitness;
    sgbest=slbest1;
    partical=[pop,slbest1,sgbest,gbest,fitnessgbest,V,sgbestf];%(fitnessgbest)
%%
%电缆拓扑分组
    count2=0;
    partical0=[];
    while isempty(partical)==0
        [~,ind]=sort(fitness);
        tempPartical(1,:)=partical(ind(1),:);
        tempFit1=zeros(1,1);
        tempFit1(1,1)=fitness(ind(1));
        tempK{1}=K{ind(1)};
        partical(ind(1),:)=[];
        fitness(ind(1))=[];
        K{ind(1)}=[];
        K(cellfun(@isempty, K)) = [];
        ind=[];
        %%
        for i=1:size(tempPartical,1)
            if any(all(partical(:,2*FJ+3:4*FJ+4)==tempPartical(i,1:2*FJ+2),2))
                %找出该个体
                position=find(ismember(partical(:,2*FJ+3:4*FJ+4),tempPartical(i,1:2*FJ+2),"rows"));
                tp=zeros(length(position),1);
                for j=1:length(position)
                    tempPartical1(j,:)=partical(position(j),:);     
                    tp(j)=fitness(position(j));
                end

                tempFit1=vertcat(tempFit1,tp);
                
                tempPartical=[tempPartical;tempPartical1];
                partical(position,:)=[];
                fitness(position)=[];
                for k=1:length(position)
                    tempK{k+1}=K{position(k)};
                    K{position(k)}=[];
                    K(cellfun(@isempty, K)) = [];
                end
                tempPartical1=[];
                position=[];
                tp=[];
            end
        end


         %%
        %第二维度差异
        for i=1:size(tempPartical,1)
            Fit=zeros(1,size(tempPartical,1));
            dif=zeros(1,size(tempPartical,1));
            dp=zeros(1,size(tempPartical,1));
            for j=1:size(tempPartical,1)
                if j==i
                    dif(j)=0;
                else
                    dp(j)=sqrt((tempPartical(i,FJ+1)-tempPartical(j,FJ+1))^2+(tempPartical(i,FJ+2)-tempPartical(j,FJ+2))^2);
                    dif(j)=((dp(j)-min(dp))/(max(dp)-min(dp)));
                end
                Fit(j)=dif(j)*tempFit1(j);
            end
            [~,ind]=sort(Fit);
            if tempFit1(ind(2))<tempFit1(i)
                tempPartical(i,2*FJ+3:4*FJ+4)=tempPartical(ind(2),1:2*FJ+2);
            end
            dif=[];
            dp=[];
            Fit=[];
            ind=[];
        end
        %%
        while isempty(tempPartical2)==0
            count2=count2+1;
            [~,ind]=sort(tempFit1);
            SGBEST(count2,:)=tempPartical(ind(1),1:2*FJ+2);
            SGBESTK{count2}=tempK{ind(1)};
            SGBESTF(count2)=tempFit1(ind(1));
            tempPartical0(1,:)=tempPartical(ind(1),:);
            tempFit=zeros(1,1);
            tempFit(1,1)=tempFit1(ind(1));
            tempPartical(ind(1),:)=[];
            tempFit1(ind(1))=[];
            tempK{ind(1)}=[];
            tempK(cellfun(@isempty, tempK)) = [];
            ind=[];
%%
            for i=1:size(tempPartical0,1)
                if any(all(tempPartical(:,2*FJ+3:4*FJ+4)==tempPartical0(i,1:2*FJ+2),2))
                    %找出该个体
                    position=find(ismember(tempPartical(:,2*FJ+3:4*FJ+4),tempPartical0(i,1:2*FJ+2),"rows"));
                    tp=zeros(length(position),1);
                    for j=1:length(position)
                        tempPartical1(j,:)=tempPartical(position(j),:);     
                        tp(j)=tempFit1(position(j));
                    end

                    tempFit=vertcat(tempFit,tp);
                
                    tempPartical0=[tempPartical0;tempPartical1];
                    tempPartical(position,:)=[];
                    tempFit1(position)=[];
                    for k=1:length(position)
                        tempK{position(k)}=[];
                        tempK(cellfun(@isempty, tempK)) = [];
                    end
                    tempPartical1=[];
                    position=[];
                    tp=[];
                end
            end
            [~,ind]=sort(tempFit);
            SGBESTlowF(count2)=tempFit(ind(end));
            SGBEST(count2,:)=tempPartical0(ind(1),1:2*FJ+2);
            SGBESTF(count2)=min(tempFit);
            for j=1:size(tempPartical0,1)
                tempPartical0(j,4*FJ+5:6*FJ+6)=SGBEST(count2,:);
                tempPartical0(j,10*FJ+12)=SGBESTF(count2);
            end
            ind=[];       
        end
%%
%小生境合并策略
        if count2>1
            dif=zeros(1,count2-1);
            dif1=zeros(1,count2-1);
            dp=zeros(1,count2-1);
            for j=1:count2-1
                for p=1:FJ+1
                    for q=p:FJ+1
                        if (SGBESTK{count2}(p,q)*SGBESTK{j}(p,q)==0)&&(SGBESTK{count2}(p,q)+SGBESTK{j}(p,q)>0)  
                            dif1(j)=dif1(j)+1;%风机排布差异
                        end
                    end
                end
                dp(j)=sqrt((SGBEST(count2,FJ+1)-SGBEST(j,FJ+1))^2+(SGBEST(count2,FJ+2)-SGBEST(j,FJ+2))^2);
                dif(j)=((dif1(j)-min(dif1))/(max(dif1)-min(dif1))+(dp(j)-min(dp))/(max(dp)-min(dp)))/2;
            end
            [~,ind]=sort(dif);
            if SGBESTF(count2)>SGBESTlowF(ind(1))
                for j=1:size(tempPartical0,1)
                    tempPartical0(j,4*FJ+5:6*FJ+6)=SGBEST(ind(1),:);
                    tempPartical0(j,10*FJ+12)=SGBESTF(ind(1));
                end
                SGBEST(count2,:)=[];
                SGBESTK{count2}=[];
                SGBESTK(cellfun(@isempty, SGBESTK)) = [];
                SGBESTF(count2)=[];
                SGBESTlowF(count2)=[];
                count2=count2-1;             
            end
            dif=[];
            dif1=[];
            dp=[];
            ind=[];
        end
%%
        partical0=[partical0;tempPartical0];
        tempPartical0=[];
        tempFit=[];

    end
    N(t)=size(SGBEST,1);
    


%%
%粒子群优化
    partical=partical0;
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